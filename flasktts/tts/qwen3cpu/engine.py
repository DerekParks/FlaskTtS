# Vendored from github.com/DerekParks/fpga-tts phase6/batch_engine.py (Apache-2.0). See phase6/CPU_OPT_PRIMER.md there.
"""Batched Qwen3-TTS talker + code predictor engine for the CPU (phase 6).

Throughput-first: B slots run in lock step, one talker step plus 15 code-predictor sub-steps per 80 ms frame for all
slots at once (matmuls with M = B instead of B separate GEMVs). Static KV caches; a slot that finishes (EOS) is
refilled with the next queued request (continuous batching). Prompt construction and the prefill reuse the HF
qwen_tts code; the decode loop, attention and sampling are reimplemented here with the same rules as HF generate
(talker: repetition penalty 1.05 on code-0 history, suppress control tokens, EOS blocked for the first 2 frames,
temperature 0.9, top-k 50; predictor: temperature 0.9, top-k 50).

  nice -n 19 .venv-teacher/bin/python phase6/batch_engine.py --check            # greedy parity vs HF generate
  nice -n 19 .venv-teacher/bin/python phase6/batch_engine.py --B 32 --requests 96  # throughput (codes only)
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F



class _Captured(Exception):
    pass


def rot_half(x):
    a, b = x.chunk(2, -1)
    return torch.cat((-b, a), -1)


@torch.inference_mode()
def hf_prefill(tm, embeds, dt, cdt=torch.bfloat16):
    """Run equal-length prompt embeddings through the HF talker model. Returns K, V (L, n, Hk, Lp, d) in cdt and the
    last hidden state (n, D)."""
    from transformers import DynamicCache
    cache = DynamicCache()
    o = tm(inputs_embeds=torch.stack(embeds).to(dt), past_key_values=cache, use_cache=True)
    ks, vs = [], []
    for l in range(len(tm.layers)):
        if hasattr(cache, "layers"):
            k, v = cache.layers[l].keys, cache.layers[l].values
        else:
            k, v = cache.key_cache[l], cache.value_cache[l]
        ks.append(k.to(cdt)); vs.append(v.to(cdt))
    return torch.stack(ks), torch.stack(vs), o.last_hidden_state[:, -1]


class Engine:
    def __init__(self, model, B=32, smax=1024, cp_len=17, compile_=False):
        self.qm = model                           # Qwen3TTSModel wrapper
        self.tk = model.model.talker              # Qwen3TTSTalkerForConditionalGeneration
        self.tm = self.tk.model                   # Qwen3TTSTalkerModel
        self.cp = self.tk.code_predictor          # ...CodePredictorModelForConditionalGeneration
        self.cpm = self.cp.model
        cfg = self.tk.config
        self.eos = cfg.codec_eos_token_id
        self.V = cfg.vocab_size
        self.dt = self.tm.norm.weight.dtype
        self.B, self.smax = B, smax
        L, Hk, d = len(self.tm.layers), cfg.num_key_value_heads, cfg.head_dim
        self.H, self.Hk, self.d = cfg.num_attention_heads, Hk, d
        self.cdt = torch.bfloat16                         # KV cache dtype (bf16 even when compute is fp32/int8)
        self.kv8 = os.environ.get("KPP_KV8", "1") == "1" and os.environ.get("KPP_ATTN", "kernel") == "kernel"
        kdt = torch.int8 if self.kv8 else self.cdt       # int8 KV: half the attention memory traffic
        self.K = torch.zeros(L, B, Hk, smax, d, dtype=kdt)
        self.Vc = torch.zeros(L, B, Hk, smax, d, dtype=kdt)
        if self.kv8:                                     # per (slot, head, position) scales
            self.Ks = torch.zeros(L, B, Hk, smax)
            self.Vs = torch.zeros(L, B, Hk, smax)
        pc = self.cp.config
        self.cK = torch.zeros(len(self.cpm.layers), B, pc.num_key_value_heads, cp_len, pc.head_dim, dtype=self.cdt)
        self.cV = torch.zeros_like(self.cK)
        self.inv_t = self.tm.rotary_emb.inv_freq.float()
        self.inv_c = self.cpm.rotary_emb.inv_freq.float()
        self.sup = torch.zeros(self.V, dtype=torch.bool)
        self.sup[self.V - 1024:] = True
        self.sup[self.eos] = False
        self.cp_emb = list(self.cpm.codec_embedding)
        self.t_emb = self.tm.codec_embedding
        # per-slot state
        self.pos = torch.zeros(B, dtype=torch.long)      # next KV write position
        self.live = torch.zeros(B, dtype=torch.bool)
        self.n = 0                                       # live slots are always 0..n-1 (dense)
        self.step = torch.zeros(B, dtype=torch.long)     # frames generated (trailing-text index)
        self.h = torch.zeros(B, cfg.hidden_size, dtype=self.dt)
        self.code0 = torch.zeros(B, dtype=torch.long)
        self.seen = torch.zeros(B, self.V, dtype=torch.bool)
        self.trail = [None] * B
        self.pad = None
        self.frames = [[] for _ in range(B)]
        self.req = [None] * B
        self.t = dict(prefill=0.0, talker=0.0, predictor=0.0, sample=0.0)
        self.greedy = False
        self.truncated = 0
        self.nbucket = 16
        self.agroup = 16                                 # attention slot group (own length per group)
        self.sort_every = 64
        self.attn_kernel = os.environ.get("KPP_ATTN", "kernel") == "kernel"
        if self.attn_kernel:
            from .attn_ext import attn_decode, attn_decode_q8, kv_q8
            self.attn_decode, self.attn_decode_q8, self.kv_q8 = attn_decode, attn_decode_q8, kv_q8
        self.cap = torch.zeros(B, dtype=torch.long)
        self.cap_per_char = 1.4
        self.nframe = 0
        self.t["sort"] = 0.0
        self.talker_core, self.cp_core = self._talker_core, self._cp_core
        self.pre, self.post = self._pre, self._post
        self.compiled = False
        self.cp8 = None
        self.pre8, self.post8 = self._pre8, self._post8
        if os.environ.get("KPP_CP_INT8", "1") == "1":
            self.cp8 = self._build_cp8()
        self.tk8 = self._build_cp8(self.tm.layers) if os.environ.get("KPP_TALKER_INT8", "1") == "1" else None   # int8 talker GEMMs (listening-checked on AVX-512)
        if compile_ == "parts":
            import torch._dynamo as dyn
            dyn.config.cache_size_limit = 256
            dyn.config.recompile_limit = 256
            dyn.config.accumulated_recompile_limit = 4096
            if os.environ.get("KPP_FREEZE", "1") == "1":            # prepacked oneDNN weights, fused QKV / gate-up
                import torch._inductor.config as ic
                ic.freezing = True
                ic.cpp.enable_concat_linear = True
            self.pre = torch.compile(self._pre, dynamic=False)
            self.post = torch.compile(self._post, dynamic=False)
            self.pre8 = torch.compile(self._pre8, dynamic=False)
            self.post8 = torch.compile(self._post8, dynamic=False)
        elif compile_:
            self.compiled = True
            import torch._dynamo as dyn
            dyn.config.cache_size_limit = 256
            dyn.config.recompile_limit = 256
            dyn.config.accumulated_recompile_limit = 4096
            self.talker_core = torch.compile(self._talker_core, dynamic=False)
            self.cp_core = torch.compile(self._cp_core, dynamic=False)

    # ---------------------------------------------------------------- prompt capture (HF code)
    def build_prompts(self, texts, voice_prompt, language="English"):
        cap = {}

        def fake_generate(**kw):
            cap.update(kw); raise _Captured

        orig = self.tk.generate
        self.tk.generate = fake_generate
        try:
            self.qm.generate_voice_clone(text=texts, language=[language] * len(texts), voice_clone_prompt=voice_prompt)
        except _Captured:
            pass
        finally:
            self.tk.generate = orig
        emb, mask, trail = cap["inputs_embeds"], cap["attention_mask"], cap["trailing_text_hidden"]
        self.pad = cap["tts_pad_embed"].reshape(-1)
        out = []
        for i in range(len(texts)):
            e = emb[i][mask[i].bool()]
            tr = trail[i]
            # trailing text was right-padded with tts_pad: strip the padding rows
            keep = ~(tr == self.pad).all(-1)
            n = int(keep.nonzero().max()) + 1 if keep.any() else 0
            out.append((e, tr[:n], int(20 + self.cap_per_char * len(texts[i]))))   # runaway guard (frames)
        return out

    # ---------------------------------------------------------------- slot admission
    def admit(self, prompt, req_id=None):
        self.admit_many([(prompt, req_id)])

    @torch.inference_mode()
    def admit_many(self, items, chunk=8):
        """items: [((embeds, trailing, cap), req_id)], appended after the live slots. Prompts of equal length prefill
        together (no padding)."""
        t0 = time.perf_counter()
        by_len = {}
        for it in items:
            by_len.setdefault(it[0][0].shape[0], []).append(it)
        for Lp, group in by_len.items():
            for c in range(0, len(group), chunk):
                g = group[c:c + chunk]
                K, V, h = hf_prefill(self.tm, [p[0] for p, _ in g], self.dt, self.cdt)
                self.admit_prefilled([(K[:, j], V[:, j], h[j], p, r) for j, (p, r) in enumerate(g)], _t=False)
        self.t["prefill"] += time.perf_counter() - t0

    @torch.inference_mode()
    def admit_prefilled(self, items, _t=True):
        """items: [(K (L,Hk,Lp,d), V, h (D,), prompt, req_id)] with KV already computed (e.g. by a prefill worker)."""
        t0 = time.perf_counter()
        assert self.n + len(items) <= self.B
        slots = torch.arange(self.n, self.n + len(items))
        self.n += len(items)
        for slot, (K, V, h, (e, tr, cap), rid) in zip(slots.tolist(), items):
            Lp = K.shape[2]
            assert Lp < self.smax
            if self.kv8:
                self.K[:, slot, :, :Lp], self.Ks[:, slot, :, :Lp] = self.kv_q8(K)
                self.Vc[:, slot, :, :Lp], self.Vs[:, slot, :, :Lp] = self.kv_q8(V)
            else:
                self.K[:, slot, :, :Lp] = K
                self.Vc[:, slot, :, :Lp] = V
            self.cap[slot] = cap
            self.pos[slot] = Lp
            self.step[slot] = 0
            self.seen[slot] = False
            self.trail[slot] = tr
            self.frames[slot] = []
            self.req[slot] = rid
            self.live[slot] = True
            self.h[slot] = h
        hs = self.h[slots]
        self.code0[slots] = self.sample_talker(self.tk.codec_head(hs).float(), slots)
        if _t:
            self.t["prefill"] += time.perf_counter() - t0

    # ---------------------------------------------------------------- sampling
    def _topk_sample(self, logits, temp=0.9, k=50):
        if self.greedy:
            return logits.argmax(-1)
        v, i = torch.topk(logits / temp, k, dim=-1)
        p = torch.softmax(v, -1)
        return i.gather(-1, torch.multinomial(p, 1)).squeeze(-1)

    def sample_talker(self, logits, slots):
        seen = self.seen[slots]
        lg = torch.where(seen, torch.where(logits > 0, logits / 1.05, logits * 1.05), logits)
        lg = lg.masked_fill(self.sup, float("-inf"))
        early = (self.step[slots] < 2)[:, None] & (torch.arange(self.V) == self.eos)
        lg = lg.masked_fill(early, float("-inf"))
        tok = self._topk_sample(lg)
        self.seen[slots, tok] = True
        return tok

    # ---------------------------------------------------------------- transformer pieces
    @staticmethod
    def _rope(x, cos, sin):
        return x * cos + rot_half(x) * sin

    def _attn_proj(self, layer, x, cos, sin):
        a = layer.self_attn
        n, T, _ = x.shape
        q = a.q_norm(a.q_proj(x).view(n, T, -1, self.d)).transpose(1, 2)
        k = a.k_norm(a.k_proj(x).view(n, T, -1, self.d)).transpose(1, 2)
        v = a.v_proj(x).view(n, T, -1, self.d).transpose(1, 2)
        return self._rope(q, cos, sin), self._rope(k, cos, sin), v

    @staticmethod
    def _post(layer, r, o):
        h = r + layer.self_attn.o_proj(o)
        return h + layer.mlp(layer.post_attention_layernorm(h))

    # ---- int8 code predictor (KPP_CP_INT8=1): per-channel int8 weights, per-token dynamic int8 activations
    def _q8w(self, w):
        """-> (oneDNN-prepacked int8 weight, per-channel scale, zero points). Activations are uint8 with zero point
        128 (oneDNN's fast u8s8 path; signed int8 activations fall back to a reference kernel ~1000x slower)."""
        w = w.detach().float()
        sw = w.abs().amax(1).clamp(min=1e-8) / 127
        wq = (w / sw[:, None]).round().clamp(-127, 127).to(torch.int8)
        return torch.ops.onednn.qlinear_prepack(wq, [self.B, w.shape[1]]), sw, torch.zeros(w.shape[0], dtype=torch.long)

    @staticmethod
    def _lin8(x, wpk, sw, zp):
        """Per-token dynamic quantisation: x_scale=1 in the GEMM, each row's scale applied to the fp32 output."""
        sh = x.shape
        xf = x.reshape(-1, sh[-1]).float()
        sx = xf.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127
        xq = ((xf / sx).round() + 128).to(torch.uint8)
        y = torch.ops.onednn.qlinear_pointwise(xq, 1.0, 128, wpk, sw, zp, None, 1.0, 0, torch.float32, "none", [], "")
        return (y * sx).to(x.dtype).reshape(*sh[:-1], -1)

    def _build_cp8(self, layers=None):
        out = []
        for layer in (self.cpm.layers if layers is None else layers):
            a, m = layer.self_attn, layer.mlp
            hold = torch.nn.Module()                     # buffers -> graph constants under inductor freezing
            for name, w in (("qkv", torch.cat((a.q_proj.weight, a.k_proj.weight, a.v_proj.weight))),
                            ("o", a.o_proj.weight), ("gu", torch.cat((m.gate_proj.weight, m.up_proj.weight))),
                            ("down", m.down_proj.weight)):
                for suf, t in zip(("w", "s", "z"), self._q8w(w)):
                    hold.register_buffer(name + suf, t)
            hold.nq, hold.nk = a.q_proj.weight.shape[0], a.k_proj.weight.shape[0]
            out.append(hold)
        return out

    def _pre8(self, W, layer, h, cos, sin):
        a = layer.self_attn
        n, T, _ = h.shape
        y = self._lin8(layer.input_layernorm(h), W.qkvw, W.qkvs, W.qkvz)
        q, k, v = y.split((W.nq, W.nk, W.nk), -1)
        q = a.q_norm(q.reshape(n, T, -1, self.d)).transpose(1, 2)
        k = a.k_norm(k.reshape(n, T, -1, self.d)).transpose(1, 2)
        v = v.reshape(n, T, -1, self.d).transpose(1, 2)
        return self._rope(q, cos, sin), self._rope(k, cos, sin), v

    def _post8(self, W, layer, r, o):
        h = r + self._lin8(o, W.ow, W.os, W.oz)
        gu = self._lin8(layer.post_attention_layernorm(h), W.guw, W.gus, W.guz)
        g, u = gu.chunk(2, -1)
        return h + self._lin8(F.silu(g) * u, W.downw, W.downs, W.downz)

    def _pre(self, layer, h, cos, sin):
        return self._attn_proj(layer, layer.input_layernorm(h), cos, sin)

    def _talker_core(self, x, cos, sin, mask, pos, S: int):
        """mask/S: list of per-group (attn_mask, S) over consecutive slot groups of self.agroup slots."""
        B = x.shape[0]
        ar = torch.arange(B)
        G = self.agroup
        h = x[:, None]
        for l, layer in enumerate(self.tm.layers):
            q, k, v = self.pre8(self.tk8[l], layer, h, cos, sin) if self.tk8 else self.pre(layer, h, cos, sin)
            qc = q.to(self.cdt)
            if self.kv8:
                kq, ks = self.kv_q8(k[:, :, 0]); vq, vs = self.kv_q8(v[:, :, 0])
                self.K[l, ar, :, pos] = kq; self.Ks[l, ar, :, pos] = ks
                self.Vc[l, ar, :, pos] = vq; self.Vs[l, ar, :, pos] = vs
                o = self.attn_decode_q8(qc[:, :, 0].contiguous(), self.K[l], self.Ks[l], self.Vc[l], self.Vs[l],
                                        pos + 1, self.d ** -0.5).reshape(B, 1, -1)
            elif self.attn_kernel:
                self.K[l, ar, :, pos] = k[:, :, 0].to(self.cdt)
                self.Vc[l, ar, :, pos] = v[:, :, 0].to(self.cdt)
                o = self.attn_decode(qc[:, :, 0].contiguous(), self.K[l], self.Vc[l], pos + 1, self.d ** -0.5)
                o = o.reshape(B, 1, -1)
            else:
                self.K[l, ar, :, pos] = k[:, :, 0].to(self.cdt)
                self.Vc[l, ar, :, pos] = v[:, :, 0].to(self.cdt)
                o = torch.cat([F.scaled_dot_product_attention(qc[g0:g0 + G], self.K[l, g0:g0 + G, :, :Sg],
                                                              self.Vc[l, g0:g0 + G, :, :Sg], attn_mask=mg,
                                                              enable_gqa=True)
                               for g0, (mg, Sg) in zip(range(0, B, G), mask)]).transpose(1, 2).reshape(B, 1, -1)
            h = self.post8(self.tk8[l], layer, h, o.to(self.dt)) if self.tk8 else self.post(layer, h, o.to(self.dt))
        return self.tm.norm(h)[:, 0]

    @torch.inference_mode()
    def talker_step(self, x):
        """x: (n, D) input embeddings for slots 0..n-1; returns final hidden (n, D). Writes KV at self.pos."""
        n = x.shape[0]
        pos = self.pos[:n]
        ang = pos[:, None].float() * self.inv_t[None]                     # n, d/2
        emb = torch.cat((ang, ang), -1)
        cos = emb.cos().to(self.dt)[:, None, None]; sin = emb.sin().to(self.dt)[:, None, None]
        groups = []
        for g0 in (range(0, n, self.agroup) if not self.attn_kernel else []):
            pg = pos[g0:g0 + self.agroup]
            Sg = int(pg.max()) + 1
            groups.append(((torch.arange(Sg)[None] <= pg[:, None])[:, None, None], Sg))
        h = self.talker_core(x, cos, sin, groups, pos, 0)
        self.pos[:n] += 1
        return h

    def _sort_slots(self):
        """Order live slots by position (descending) so attention groups have similar lengths."""
        n = self.n
        perm = torch.argsort(self.pos[:n], descending=True)
        if torch.equal(perm, torch.arange(n)):
            return
        P = int(self.pos[:n].max())
        for l in range(self.K.shape[0]):
            self.K[l, :n, :, :P] = self.K[l, perm, :, :P]
            self.Vc[l, :n, :, :P] = self.Vc[l, perm, :, :P]
        for t in (self.pos, self.step, self.h, self.code0, self.seen, self.cap):
            t[:n] = t[perm]
        pl = perm.tolist()
        for name in ("trail", "frames", "req"):
            lst = getattr(self, name)
            lst[:n] = [lst[i] for i in pl]

    def _cp_core(self, x, g: int, p0: int):
        B, T, _ = x.shape
        S = p0 + T
        ang = torch.arange(p0, S).float()[:, None] * self.inv_c[None]
        emb = torch.cat((ang, ang), -1)
        cos = emb.cos().to(self.dt); sin = emb.sin().to(self.dt)
        mask = None if T == 1 else torch.ones(T, S, dtype=torch.bool).tril(S - T)
        lens = torch.full((B,), S, dtype=torch.long)
        y = x
        for l, layer in enumerate(self.cpm.layers):
            q, k, v = self.pre8(self.cp8[l], layer, y, cos, sin) if self.cp8 else self.pre(layer, y, cos, sin)
            self.cK[l, :B, :, p0:S] = k.to(self.cdt)
            self.cV[l, :B, :, p0:S] = v.to(self.cdt)
            if T == 1 and self.attn_kernel:
                o = self.attn_decode(q[:, :, 0].to(self.cdt).contiguous(), self.cK[l, :B], self.cV[l, :B],
                                     lens, self.d ** -0.5).reshape(B, 1, -1)
            else:
                o = F.scaled_dot_product_attention(q.to(self.cdt), self.cK[l, :B, :, :S], self.cV[l, :B, :, :S],
                                                   attn_mask=mask, enable_gqa=True).transpose(1, 2).reshape(B, T, -1)
            y = self.post8(self.cp8[l], layer, y, o.to(self.dt)) if self.cp8 else self.post(layer, y, o.to(self.dt))
        y = self.cpm.norm(y[:, -1])
        return self.cp.lm_head[g](y).float()

    @torch.inference_mode()
    def predictor_frame(self, h, code0):
        """h: (B, D) talker hidden, code0: (B,) -> codes (B, 15) for codebooks 1..15 and their embeddings sum."""
        x = self.cp.small_to_mtp_projection(torch.stack((h, self.t_emb(code0)), 1))   # B,2,D
        codes = []
        esum = torch.zeros_like(h)
        p0 = 0
        for g in range(15):
            T = x.shape[1]
            logits = self.cp_core(x, g, p0)
            c = self._topk_sample(logits)
            codes.append(c)
            e = self.cp_emb[g](c)
            esum = esum + e
            x = self.cp.small_to_mtp_projection(e[:, None])
            p0 += T
        return torch.stack(codes, 1), esum

    # ---------------------------------------------------------------- one frame for all slots
    def _move(self, j, s):
        """Move slot j's state into slot s (swap-remove compaction)."""
        P = int(self.pos[j])
        self.K[:, s, :, :P] = self.K[:, j, :, :P]
        self.Vc[:, s, :, :P] = self.Vc[:, j, :, :P]
        if self.kv8:
            self.Ks[:, s, :, :P] = self.Ks[:, j, :, :P]
            self.Vs[:, s, :, :P] = self.Vs[:, j, :, :P]
        for t in (self.pos, self.step, self.h, self.code0, self.seen, self.cap):
            t[s] = t[j]
        for lst in (self.trail, self.frames, self.req):
            lst[s] = lst[j]

    def _retire(self, dead):
        """Remove finished slots, keeping live ones dense in 0..n-1. Returns [(req_id, frames)]."""
        out = [(self.req[s], self.frames[s]) for s in dead]
        dead = set(dead)
        for s in sorted(dead):
            while self.n > 0 and (self.n - 1) in dead:
                self.n -= 1
            if s >= self.n:
                continue
            self._move(self.n - 1, s)
            dead.discard(s)                              # s now holds a live request
            self.n -= 1
        self.live[:] = False
        self.live[:self.n] = True
        self.pos[self.n:] = 0                            # free slots: harmless padding rows (see frame)
        self.step[self.n:] = 0
        return out

    @torch.inference_mode()
    def frame(self):
        """Advance every live slot one frame. Returns [(req_id, frames)] for requests that finished."""
        n = self.n
        done = self._retire((self.code0[:n] == self.eos).nonzero().flatten().tolist())
        n = self.n
        if n == 0:
            return done
        self.nframe += 1
        if not self.attn_kernel and self.nframe % self.sort_every == 0:
            ts = time.perf_counter(); self._sort_slots(); self.t["sort"] += time.perf_counter() - ts
        nb = min(self.B, -(-n // self.nbucket) * self.nbucket)     # computed rows: few distinct shapes
        t0 = time.perf_counter()
        rest, esum = self.predictor_frame(self.h[:nb], self.code0[:nb])
        t1 = time.perf_counter()
        x = self.t_emb(self.code0[:nb]) + esum
        for s in range(n):
            st = int(self.step[s])
            tr = self.trail[s]
            x[s] += tr[st] if st < tr.shape[0] else self.pad
            self.frames[s].append(torch.cat((self.code0[s:s + 1], rest[s])).tolist())
        self.step[:nb] += 1
        h = self.talker_step(x)
        t2 = time.perf_counter()
        self.h[:nb] = h
        logits = self.tk.codec_head(h).float()
        self.code0[:nb] = self.sample_talker(logits, torch.arange(nb))
        t3 = time.perf_counter()
        self.t["predictor"] += t1 - t0; self.t["talker"] += t2 - t1; self.t["sample"] += t3 - t2
        over = ((self.pos[:n] >= self.smax - 1) | (self.step[:n] >= self.cap[:n])).nonzero().flatten().tolist()
        if over:
            self.truncated += len(over)
            done += self._retire(over)
        return done


