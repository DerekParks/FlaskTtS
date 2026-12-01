# Vendored from github.com/DerekParks/fpga-tts phase6/stream_decoder.py (Apache-2.0). See phase6/CPU_OPT_PRIMER.md there.
"""Stateful streaming Qwen3-TTS-12Hz codec decoder: exact chunked decoding with no recomputed context.

Wraps the HF Qwen3TTSTokenizerV2Decoder. Each call decodes F new frames per stream for B streams and returns the new
state; state carries
  - every causal conv's last (k-1)*dilation input samples (in place of its left zero padding),
  - every kernel-2s transposed conv's overlapping tail (its last s outputs, minus bias), added to the next chunk,
  - the pre-transformer's last W-1 keys/values per layer and their absolute positions (sliding window W = 72).
Functional (state in, state out), so it compiles once per (B, F). Equal to a full decode up to float rounding.

  .venv-teacher/bin/python phase6/stream_decoder.py --check     # chunked vs full decode on stored codes
  .venv-teacher/bin/python phase6/stream_decoder.py --bench --B 8 --F 8 --threads 4
"""
import argparse, json, os, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F



CL = torch.channels_last
SCALES = Path(__file__).resolve().parent / "dec_int8_xamax.json"


class StreamDecoder(torch.nn.Module):
    def __init__(self, dec, cl=True, q8=None):
        """cl: run the conv stack on (B, C, 1, T) channels-last tensors with 4-D weights (oneDNN's fast layout; 1x1
        convs become plain GEMMs, ~1.2-6x faster per conv than NCL conv1d). Same math, same state semantics."""
        super().__init__()
        from qwen_tts.core.tokenizer_12hz import modeling_qwen3_tts_tokenizer_v2 as M
        self.M = M
        self.dec = dec
        self.W = dec.config.sliding_window
        self.cl = cl
        self.q8 = False
        self.cdt = next(dec.parameters()).dtype
        self.xamax = None                                                # calibration: conv index -> input amax
        if q8 is None:                                                   # default: int8 convs only on AVX2 CPUs
            from .attn_ext import isa
            q8 = os.environ.get("KPP_DEC_INT8", "1" if isa() == "avx2" else "0") == "1"
        self.wkey, self.convs, self.pconv = {}, {}, {}
        self.polyT = os.environ.get("KPP_POLYT", "1") == "1"
        if cl:
            for i, m in enumerate(dec.modules()):
                if isinstance(m, torch.nn.Conv1d):
                    self._add_conv(str(i), m)
                elif isinstance(m, torch.nn.ConvTranspose1d):
                    self.register_buffer(f"w4_{i}", m.weight.detach()[:, :, None].contiguous(memory_format=CL),
                                         persistent=False)
                    self.wkey[id(m)] = str(i)
                    if self.polyT:
                        self.pconv[id(m)] = pc = self._polyphase(m)
                        self._add_conv(f"t{i}", pc)
            self.snake_p = {}
            for m in dec.modules():
                if isinstance(m, M.SnakeBeta):
                    self.snake_p[id(m)] = (m.alpha.detach().exp(),
                                           1.0 / (m.beta.detach().exp() + m.no_div_by_zero))

        if q8:
            self.quantize(json.load(open(os.environ.get("KPP_DEC_SCALES", SCALES))))

    def _add_conv(self, key, m):
        self.register_buffer(f"w4_{key}", m.weight.detach()[:, :, None].contiguous(memory_format=CL), persistent=False)
        if m.groups == 1:                                                # tap-major GEMM weight (O, k*C)
            O, C, k = m.weight.shape
            self.register_buffer(f"wm_{key}", m.weight.detach().permute(0, 2, 1).reshape(O, k * C).contiguous(),
                                 persistent=False)
        self.wkey[id(m)] = key
        self.convs[key] = m

    @staticmethod
    def _polyphase(m):
        """ConvTranspose1d (stride s, kernel s or 2s) as a causal conv over the input: output phase r of step t is
        W[:, :, r]^T x[t] + W[:, :, r+s]^T x[t-1], i.e. a kernel-2 conv (kernel 1 if k == s) with O*s channels
        ordered (r, o), then an interleave. The overlapping tail carry becomes one frame of input state."""
        W = m.weight.detach()                                            # Cin, O, k
        Cin, O, k = W.shape
        s = m.stride[0]
        assert k in (s, 2 * s)
        taps = [W[:, :, :s]] if k == s else [W[:, :, s:], W[:, :, :s]]   # tap 0 = x[t-1], tap 1 = x[t]
        w = torch.stack([t.permute(2, 1, 0).reshape(s * O, Cin) for t in taps], -1)   # (r,o), Cin, taps
        pc = torch.nn.Conv1d(Cin, s * O, len(taps), bias=m.bias is not None).to(W.dtype)
        with torch.no_grad():
            pc.weight.copy_(w)
            if m.bias is not None:
                pc.bias.copy_(m.bias.detach().repeat(s))
        return pc.requires_grad_(False)

    def quantize(self, xamax):
        """Static int8 convs (oneDNN u8s8, 2-3.6x fp32/bf16 conv throughput): per-channel int8 weights, per-conv
        activation scale from calibration (xamax: conv module index -> max |input|)."""
        skip = set(os.environ.get("KPP_DEC_INT8_SKIP", "").split(","))
        for i, m in self.convs.items():
            if i not in xamax or i in skip:
                continue
            w = m.weight.detach().float()[:, :, None]
            e = xamax[i]
            if isinstance(e, dict):                                      # SmoothQuant: x/sm per channel, w*sm
                sm = torch.tensor(e["s"], dtype=torch.float32)
                w = w * sm[None, :, None, None]
                xs = float(e["a"]) / 127
                self.register_buffer(f"qm_{i}", 1.0 / (sm * xs), persistent=False)
            else:
                xs = float(e) / 127
            ws = w.abs().amax((1, 2, 3)).clamp(min=1e-8) / 127
            wq = (w / ws[:, None, None, None]).round().clamp(-127, 127).to(torch.int8)
            self.register_buffer(f"qw_{i}", torch.ops.onednn.qconv_prepack(
                wq, ws, xs, 128, [1, 1], [0, 0], [1, m.dilation[0]], 1, None), persistent=False)
            self.register_buffer(f"qs_{i}", ws, persistent=False)
            self.register_buffer(f"qz_{i}", torch.zeros(len(ws), dtype=torch.long), persistent=False)
            setattr(self, f"qx_{i}", xs)
        self.q8 = True

    @torch.inference_mode()
    def calibrate(self, codes_list, Fn=16, pct=1.0, alpha=None):
        """Record max |input| of every non-grouped conv (except the 1-channel output conv) over some utterances.
        alpha: SmoothQuant -- first record per-channel max |x|, set per-channel factors
        sm = amax_x^alpha / amax_w^(1-alpha), then record the quantile of x / sm."""
        self.pct, self.smooth = pct, None
        if alpha is not None:
            self.xamax, self.xchan = {}, {}
            for c in codes_list:
                stream_decode(self, c, Fn)
            self.smooth = {}
            for i, ax in self.xchan.items():
                aw = self.convs[i].weight.detach().float().abs().amax((0, 2)).clamp(min=1e-5)
                sm = ax.clamp(min=1e-5) ** alpha / aw ** (1 - alpha)
                self.smooth[i] = sm / sm.log().mean().exp()             # geometric mean 1
            self.xchan = None
        self.xamax = {}
        for c in codes_list:
            stream_decode(self, c, Fn)
        out, self.xamax = self.xamax, None
        if self.smooth:
            out = {i: {"a": v, "s": [round(float(t), 6) for t in self.smooth[i]]} for i, v in out.items()}
        self.smooth = None
        return out

    # ------------------------------------------------------------------ channels-last pieces
    # Activations are (B, T, C) contiguous = the memory of a channels-last (B, C, 1, T) tensor. Time-axis cats and
    # elementwise ops stay on the 3-D tensor; the 4-D view is made only at the conv call (so inductor never
    # materialises a transposed copy).
    @staticmethod
    def _v4(x):
        return x.transpose(1, 2)[:, :, None]                            # B,T,C -> B,C,1,T channels-last view

    @staticmethod
    def _v3(y):
        return y[:, :, 0].transpose(1, 2)                               # B,C,1,T channels-last -> B,T,C view

    def _conv4(self, m, x, st, new, res=None):
        """Causal conv on (B, T, C) (+ res). m: CausalConvNet (has .conv and .padding) or a bare Conv1d."""
        c = m.conv if hasattr(m, "conv") else m
        pad = getattr(m, "padding", 0) if hasattr(m, "conv") else 0
        return self._cc(c, x, pad, st, new, res)

    def _cc(self, c, x, pad, st, new, res=None):
        i = self.wkey[id(c)]
        k, d, g = c.kernel_size[0], c.dilation[0], c.groups
        q8 = self.q8 and hasattr(self, f"qw_{i}")
        if q8:                                                           # quantise before the cat: state stays uint8
            xs = getattr(self, f"qx_{i}")
            qm = getattr(self, f"qm_{i}", None)
            x = ((x.float() * qm if qm is not None else x.float() / xs).round() + 128).clamp(0, 255).to(torch.uint8)
        if pad:
            s = st.pop(0) if st is not None else x.new_full((x.shape[0], pad, x.shape[2]), 128 if q8 else 0)
            x = torch.cat((s, x), 1)
            new.append(x[:, x.shape[1] - pad:])
        Tout = x.shape[1] - (k - 1) * d
        if self.xamax is not None and g == 1 and c.out_channels > 1:
            if getattr(self, "xchan", None) is not None:
                a = x.detach().abs().float().amax((0, 1))
                self.xchan[i] = torch.maximum(self.xchan[i], a) if i in self.xchan else a
            sm = self.smooth.get(i) if getattr(self, "smooth", None) else None
            ax = (x.detach().abs().float() / (sm if sm is not None else 1)).flatten()
            v = float(ax.max()) if self.pct >= 1 else float(torch.kthvalue(ax, max(1, int(self.pct * ax.numel())))[0])
            self.xamax[i] = max(self.xamax.get(i, 0.0), v)
        if q8:                                                           # static int8 conv
            y = torch.ops.onednn.qconv2d_pointwise(
                self._v4(x), xs, 128, getattr(self, f"qw_{i}"), getattr(self, f"qs_{i}"),
                getattr(self, f"qz_{i}"), None, [1, 1], [0, 0], [1, d], 1, 1.0, 0, torch.float32, "none", [], "")
            y = (self._v3(y) + c.bias.float()).to(self.cdt)
            return y if res is None else y + res
        if g == 1 and k > 1 and Tout <= 256:                            # short input: im2col GEMM beats oneDNN conv
            cols = torch.cat([x[:, j * d:j * d + Tout] for j in range(k)], -1)
            y = F.linear(cols, getattr(self, f"wm_{i}"), c.bias)        # B, Tout, O
            return y if res is None else y + res
        if g == 1 and k == 1 and os.environ.get("KPP_LIN1", "0") == "1":
            y = F.linear(x, getattr(self, f"wm_{i}"), c.bias)
            return y if res is None else y + res
        y = F.conv2d(self._v4(x), getattr(self, f"w4_{i}"), c.bias, dilation=(1, d), groups=g)
        return self._v3(y if res is None else y + self._v4(res))     # 4-D add: inductor fuses it into the conv

    def _convT4(self, m, x, st, new):
        c = m.conv
        k, s = c.kernel_size[0], c.stride[0]
        assert k == s or (k == 2 * s and m.right_pad == s)
        if self.polyT:
            y = self._cc(self.pconv[id(c)], x, 0 if k == s else 1, st, new)       # B, L, s*O
            return y.reshape(y.shape[0], y.shape[1] * s, -1)
        y = self._v3(F.conv_transpose2d(self._v4(x), getattr(self, f"w4_{self.wkey[id(c)]}"), c.bias, stride=(1, s)))
        if k == s:
            return y
        L = x.shape[1]
        carry = st.pop(0) if st is not None else y.new_zeros(y.shape[0], s, y.shape[2])
        y = torch.cat((y[:, :s] + carry, y[:, s:]), 1)
        b = c.bias if c.bias is not None else 0
        new.append(y[:, L * s:] - b)
        return y[:, :L * s]

    def _snake4(self, m, x):
        a, ib = self.snake_p[id(m)]
        return x + ib * torch.sin(x * a) ** 2

    def _upsample_decode4(self, h, st, new):
        """h: (B, T, C) pre-transformer output -> wav (B, T*1920)."""
        d = self.dec
        for tconv, cnx in d.upsample:
            h = self._convT4(tconv, h, st, new)
            r = h
            z = self._conv4(cnx.dwconv, h, st, new)                     # B, T, C
            z = cnx.pwconv2(cnx.act(cnx.pwconv1(cnx.norm(z))))
            h = r + cnx.gamma * z
        blocks = list(d.decoder)
        h = self._conv4(blocks[0], h, st, new)
        for blk in blocks[1:-2]:
            snake, tconv, *units = blk.block
            h = self._convT4(tconv, self._snake4(snake, h), st, new)
            for u in units:
                r = h
                z = self._conv4(u.conv1, self._snake4(u.act1, h), st, new)
                h = self._conv4(u.conv2.conv, self._snake4(u.act2, z), None, new, res=r)
        h = self._conv4(blocks[-1], self._snake4(blocks[-2], h), st, new)
        return h[:, :, 0]

    # ------------------------------------------------------------------ stateful pieces
    def _conv(self, m, x, st, new):
        pad = m.padding
        assert m.stride == 1
        if pad == 0:
            return m.conv(x)
        s = st.pop(0) if st is not None else x.new_zeros(x.shape[0], x.shape[1], pad)
        xf = torch.cat((s, x), -1)
        new.append(xf[..., xf.shape[-1] - pad:])
        return m.conv(xf)

    def _convT(self, m, x, st, new):
        k, s = m.conv.kernel_size[0], m.conv.stride[0]
        y = m.conv(x)                                                    # (L-1)*s + k
        if k == s:
            return y
        assert k == 2 * s and m.right_pad == s
        L = x.shape[-1]
        carry = st.pop(0) if st is not None else y.new_zeros(y.shape[0], y.shape[1], s)
        y = torch.cat((y[..., :s] + carry, y[..., s:]), -1)
        b = m.conv.bias[None, :, None] if m.conv.bias is not None else 0
        new.append(y[..., L * s:] - b)
        return y[..., :L * s]

    def _snake(self, m, x):
        return m(x)

    # ------------------------------------------------------------------ forward
    def forward(self, codes, pos, st=None):
        """codes (B,16,F) long; pos (B,) long = frames already decoded per stream; st = state list or None (zeros).
        Returns wav (B, F*1920) and the new state list."""
        d = self.dec
        st = list(st) if st is not None else None
        new = []
        B, _, Fn = codes.shape
        h = d.quantizer.decode(codes)
        h = self._conv(d.pre_conv, h, st, new).transpose(1, 2)
        tm = d.pre_transformer
        x = tm.input_proj(h)
        posi = pos[:, None] + torch.arange(Fn)[None]                      # B,F
        cos, sin = tm.rotary_emb(x, posi)
        W1 = self.W - 1
        if st is not None:
            kpos_old = st.pop(0)
        else:
            kpos_old = torch.full((B, W1), -(10 ** 9), dtype=torch.long)
        kpos = torch.cat((kpos_old, posi), 1)                             # B, W1+F
        new.append(kpos[:, -W1:])
        mask = ((kpos[:, None, :] <= posi[:, :, None]) & (kpos[:, None, :] > posi[:, :, None] - self.W))[:, None]
        for layer in tm.layers:
            a = layer.self_attn
            y = layer.input_layernorm(x)
            hs = (B, Fn, -1, a.head_dim)
            q = a.q_proj(y).view(hs).transpose(1, 2)
            k = a.k_proj(y).view(hs).transpose(1, 2)
            v = a.v_proj(y).view(hs).transpose(1, 2)
            q, k = self.M.apply_rotary_pos_emb(q, k, cos, sin)
            if st is not None:
                K0, V0 = st.pop(0), st.pop(0)
            else:
                K0 = k.new_zeros(B, k.shape[1], W1, a.head_dim); V0 = torch.zeros_like(K0)
            Kf, Vf = torch.cat((K0, k), 2), torch.cat((V0, v), 2)
            new += [Kf[:, :, -W1:], Vf[:, :, -W1:]]
            o = F.scaled_dot_product_attention(q, Kf, Vf, attn_mask=mask, scale=a.scaling,
                                               enable_gqa=a.num_key_value_groups > 1)
            x = x + layer.self_attn_layer_scale(a.o_proj(o.transpose(1, 2).reshape(B, Fn, -1)))
            x = x + layer.mlp_layer_scale(layer.mlp(layer.post_attention_layernorm(x)))
        h = tm.output_proj(tm.norm(x))
        if self.cl:
            wav = self._upsample_decode4(h, st, new)
            assert st is None or not st
            return wav.clamp(-1, 1), new
        h = h.permute(0, 2, 1)
        for tconv, cnx in d.upsample:
            h = self._convT(tconv, h, st, new)
            r = h
            z = self._conv(cnx.dwconv, h, st, new).permute(0, 2, 1)
            z = cnx.pwconv2(cnx.act(cnx.pwconv1(cnx.norm(z))))
            h = r + (cnx.gamma * z).permute(0, 2, 1)
        blocks = list(d.decoder)
        h = self._conv(blocks[0], h, st, new)
        for blk in blocks[1:-2]:
            snake, tconv, *units = blk.block
            h = self._convT(tconv, snake(h), st, new)
            for u in units:
                r = h
                z = self._conv(u.conv1, u.act1(h), st, new)
                h = u.conv2.conv(u.act2(z)) + r
        h = self._conv(blocks[-1], blocks[-2](h), st, new)
        assert st is None or not st
        return h.clamp(-1, 1)[:, 0], new

    def init_state(self, B, dtype):
        with torch.inference_mode():
            _, s = self.forward(torch.zeros(B, 16, 1, dtype=torch.long), torch.zeros(B, dtype=torch.long))
        out = []
        for t in s:
            if t.dtype == torch.long:
                out.append(torch.full_like(t, -(10 ** 9)))
            elif t.dtype == torch.uint8:                                 # int8 conv input state: zero point
                out.append(torch.full_like(t, 128))
            else:
                out.append(torch.zeros_like(t, dtype=dtype))
        return out


def stream_decode(sd, codes, Fn, fn=None):
    """codes (1,16,T) -> wav via chunks of Fn frames (last chunk end-padded; causal, so padding is harmless)."""
    fn = fn if fn is not None else sd
    T = codes.shape[-1]
    st = sd.init_state(1, next(sd.dec.parameters()).dtype)
    out = []
    for s in range(0, T, Fn):
        c = codes[..., s:s + Fn]
        n = c.shape[-1]
        if n < Fn:
            c = torch.cat((c, c[..., -1:].expand(-1, -1, Fn - n)), -1)
        w, st = fn(c, torch.tensor([s]), st)
        out.append(w[:, :n * 1920])
    return torch.cat(out, -1)


