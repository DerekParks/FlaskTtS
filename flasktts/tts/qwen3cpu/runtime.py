"""Long-lived CPU runtime for Qwen3-TTS: one engine process plus decoder worker processes.

The engine (talker + code predictor, batched over a job's chunks) and the codec decoder run in separate processes
so decoding overlaps generation. Processes are spawned once and stay resident between jobs, since compiling takes
minutes on the first job.

CPU layout (one logical CPU per physical core; SMT siblings halve speed):
- at least 12 cores: engine on the first half, two decoder workers on the second half (the 9950X layout);
- fewer: engine and one decoder worker share every core, with OMP_WAIT_POLICY=PASSIVE so they don't spin.
"""
import os
import queue
import time
import traceback
from dataclasses import dataclass, field
from typing import List, Optional

DEC_F = 16          # frames per decoder call
DEC_B = 2           # utterances decoded in lock step per worker
SR = 24000
SAMPLES_PER_FRAME = 1920
DEBUG = os.environ.get("QWEN3_CPU_DEBUG", "") not in ("", "0")


def _dbg(*a):
    if DEBUG:
        print(f"[qwen3cpu {os.getpid()} {time.monotonic():.2f}]", *a, flush=True)


def physical_cpus() -> List[int]:
    """One logical CPU per physical core, from this process's affinity mask."""
    out, seen = [], set()
    for c in sorted(os.sched_getaffinity(0)):
        try:
            with open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") as f:
                sib = f.read().strip()
        except OSError:
            sib = str(c)
        if sib not in seen:
            seen.add(sib)
            out.append(c)
    return out


def parse_cpus(spec: str) -> List[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


@dataclass
class Layout:
    engine: List[int]
    decoders: List[List[int]]
    shared: bool = False


def plan_layout(engine_spec: str = "", dec_spec: str = "", workers: int = 0) -> Layout:
    if engine_spec:
        eng = parse_cpus(engine_spec)
        dec = parse_cpus(dec_spec) if dec_spec else eng
        w = workers or (2 if len(dec) >= 8 and dec != eng else 1)
        per = max(1, len(dec) // w)
        return Layout(eng, [dec[i * per:(i + 1) * per] for i in range(w)], shared=bool(set(eng) & set(dec)))
    phys = physical_cpus()
    if len(phys) >= 12:
        half = len(phys) // 2
        dec = phys[half:]
        w = workers or 2
        per = len(dec) // w
        return Layout(phys[:half], [dec[i * per:(i + 1) * per] for i in range(w)])
    return Layout(phys, [phys], shared=True)


def _load_decoder(model_id: str, dtype):
    from huggingface_hub import snapshot_download
    from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Model
    import torch
    path = snapshot_download(model_id, allow_patterns=["speech_tokenizer/*"])
    m = Qwen3TTSTokenizerV2Model.from_pretrained(os.path.join(path, "speech_tokenizer"), torch_dtype=torch.float32)
    return m.eval().decoder.to(dtype)


def dec_main(wid: int, cpus: List[int], model_id: str, q_in, q_out):
    """Decoder worker: streams each finished request's codes through the stateful decoder, DEC_F frames per call."""
    os.sched_setaffinity(0, cpus)
    import numpy as np
    import torch
    torch.set_num_threads(len(cpus))
    from .attn_ext import compute_dtype
    from .stream_decoder import StreamDecoder
    import torch._inductor.config as ic
    ic.freezing = True                                         # prepacked oneDNN conv weights
    try:
        cdt = compute_dtype()
        sd = StreamDecoder(_load_decoder(model_id, cdt))
        f = torch.compile(sd, dynamic=False)
        st0 = {}
        with torch.inference_mode():
            for b in range(1, DEC_B + 1):
                st0[b] = sd.init_state(b, cdt)
                z = torch.zeros(b, 16, DEC_F, dtype=torch.long)
                _, s1 = f(z, torch.zeros(b, dtype=torch.long), [t.clone() for t in st0[b]])
                f(z, torch.full((b,), DEC_F, dtype=torch.long), s1)   # the returned state has other strides
    except BaseException:
        q_out.put(("error", wid, traceback.format_exc()))
        return
    q_out.put(("ready", wid, None))
    while True:
        item = q_in.get()
        if item is None:
            return
        items = [item]
        _dbg(f"dec{wid} got {item[0]} T={len(item[1])}")
        while len(items) < DEC_B:
            try:
                it = q_in.get_nowait()
            except queue.Empty:
                break
            if it is None:
                q_in.put(None)
                break
            items.append(it)
            _dbg(f"dec{wid} also got {it[0]} T={len(it[1])}")
        try:
            cs = [torch.tensor(fr, dtype=torch.long).T for _, fr in items]          # (16, T) each
            Ts = [c.shape[-1] for c in cs]
            Tm = -(-max(Ts) // DEC_F) * DEC_F
            c = torch.stack([torch.cat((x, x[:, -1:].expand(-1, Tm - x.shape[-1])), -1) for x in cs])
            b = len(items)
            st = [t.clone() for t in st0[b]]
            outs = []
            with torch.inference_mode():
                for s0 in range(0, Tm, DEC_F):
                    w, st = f(c[..., s0:s0 + DEC_F].contiguous(), torch.full((b,), s0, dtype=torch.long), st)
                    outs.append(w.float())
            wav = torch.cat(outs, -1).reshape(b, -1).numpy()
            for j, (key, _) in enumerate(items):
                q_out.put(("wav", key, np.ascontiguousarray(wav[j, :Ts[j] * SAMPLES_PER_FRAME])))
                _dbg(f"dec{wid} sent {key}")
        except BaseException:
            for key, _ in items:
                q_out.put(("error", key, traceback.format_exc()))


def engine_main(cpus: List[int], cfg: dict, q_job, q_res, q_dec):
    """Engine process: generates codes for a job's chunks in one continuous batch and hands each finished chunk to
    the decoder workers."""
    os.sched_setaffinity(0, cpus)
    import torch
    torch.set_num_threads(len(cpus))
    try:
        from qwen_tts import Qwen3TTSModel
        from .attn_ext import compute_dtype
        from .engine import Engine
        m = Qwen3TTSModel.from_pretrained(cfg["model_id"], device_map="cpu", dtype=compute_dtype(),
                                          attn_implementation="sdpa")
        vp = m.create_voice_clone_prompt(ref_audio=cfg["ref_audio"], ref_text=cfg["ref_text"])
        eng = Engine(m, B=cfg["batch"], smax=cfg["smax"], compile_="parts")
    except BaseException:
        q_res.put(("error", None, traceback.format_exc()))
        return
    q_res.put(("ready", None, None))
    while True:
        job = q_job.get()
        if job is None:
            return
        job_id, texts = job
        try:
            t0 = time.perf_counter()
            prompts = eng.build_prompts(texts, vp)
            pending = list(range(len(texts)))
            k = min(len(pending), eng.B)
            eng.admit_many([(prompts[i], i) for i in pending[:k]])
            pending = pending[k:]
            nframes, sent = 0, set()
            while eng.n:
                for rid, frames in eng.frame():
                    sent.add(rid)
                    q_dec.put(((job_id, rid), frames))
                    _dbg(f"engine dispatched {(job_id, rid)} T={len(frames)}")
                    nframes += len(frames)
                k = min(len(pending), eng.B - eng.n)
                if k:
                    eng.admit_many([(prompts[i], i) for i in pending[:k]])
                    pending = pending[k:]
            lost = sorted(set(range(len(texts))) - sent)
            if lost:                                     # never leave the client waiting for chunks that won't come
                raise RuntimeError(f"engine finished without generating chunks {lost}")
            q_res.put(("generated", job_id, (nframes, time.perf_counter() - t0, eng.truncated)))
        except BaseException:
            q_res.put(("error", job_id, traceback.format_exc()))


@dataclass
class Runtime:
    """Client side, living in the Huey worker: owns the processes, submits jobs, gathers wavs in text order."""
    model_id: str
    ref_audio: str
    ref_text: str
    batch: int = 32
    smax: int = 1024
    engine_cpus: str = ""
    dec_cpus: str = ""
    dec_workers: int = 0
    layout: Optional[Layout] = None
    procs: list = field(default_factory=list)

    def start(self):
        import torch.multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.layout = lay = plan_layout(self.engine_cpus, self.dec_cpus, self.dec_workers)
        self.q_job, self.q_res, self.q_dec, self.q_wav = ctx.Queue(), ctx.Queue(), ctx.Queue(), ctx.Queue()
        # compiled graphs persist across restarts (mount ~/.cache/flasktts in docker): first job minutes faster
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.expanduser("~/.cache/flasktts/inductor"))
        old = os.environ.get("OMP_WAIT_POLICY")
        if lay.shared:
            os.environ["OMP_WAIT_POLICY"] = "PASSIVE"           # inherited by the spawned children only
        try:
            cfg = dict(model_id=self.model_id, ref_audio=self.ref_audio, ref_text=self.ref_text, batch=self.batch,
                       smax=self.smax)
            self.procs = [ctx.Process(target=engine_main, args=(lay.engine, cfg, self.q_job, self.q_res, self.q_dec),
                                      daemon=True, name="qwen3cpu-engine")]
            self.procs += [ctx.Process(target=dec_main, args=(i, c, self.model_id, self.q_dec, self.q_wav),
                                       daemon=True, name=f"qwen3cpu-dec{i}")
                           for i, c in enumerate(lay.decoders)]
            for p in self.procs:
                p.start()
        finally:
            if lay.shared:
                if old is None:
                    os.environ.pop("OMP_WAIT_POLICY", None)
                else:
                    os.environ["OMP_WAIT_POLICY"] = old
        print(f"Qwen3-TTS CPU runtime: engine cores {lay.engine}, decoder cores {lay.decoders}"
              f"{' (shared)' if lay.shared else ''}", flush=True)
        self._wait_ready()

    def _wait_ready(self):
        need_dec = len(self.layout.decoders)
        engine_ready = False
        while not engine_ready or need_dec:
            got = False
            for src in (self.q_res, self.q_wav):
                try:
                    kind, who, msg = src.get(timeout=1)
                except queue.Empty:
                    continue
                got = True
                if kind == "error":
                    self.stop()
                    raise RuntimeError(f"Qwen3-TTS CPU runtime failed to start:\n{msg}")
                if src is self.q_res:
                    engine_ready = True
                else:
                    need_dec -= 1
            if not got:
                self._check_alive()

    def _check_alive(self):
        dead = [p.name for p in self.procs if not p.is_alive()]
        if dead:
            self.stop()
            raise RuntimeError(f"Qwen3-TTS CPU runtime process died: {dead}")

    def synth(self, job_id: str, texts: List[str]):
        """-> list of float32 wavs (24 kHz), one per text, plus generation stats."""
        self.q_job.put((job_id, texts))
        wavs, stats = {}, None
        while len(wavs) < len(texts) or stats is None:
            got = False
            for q in (self.q_wav, self.q_res):
                try:
                    kind, key, val = q.get(timeout=0.5)
                except queue.Empty:
                    continue
                got = True
                _dbg(f"client got {kind} {key}")
                if kind == "error":
                    raise RuntimeError(f"Qwen3-TTS CPU runtime error:\n{val}")
                if kind == "generated" and key == job_id:
                    stats = val
                elif kind == "wav" and key[0] == job_id:
                    wavs[key[1]] = val
            if not got:
                self._check_alive()
        return [wavs[i] for i in range(len(texts))], stats

    def stop(self):
        for q, n in ((getattr(self, "q_job", None), 1), (getattr(self, "q_dec", None), len(self.procs))):
            if q is not None:
                for _ in range(n):
                    try:
                        q.put_nowait(None)
                    except Exception:
                        pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        self.procs = []
