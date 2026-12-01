"""Benchmark the CPU Qwen3-TTS runtime on this machine, outside Flask.

  python -m flasktts.tts.qwen3cpu.bench [text_file] [--reps 3] [--chunk 200] [--out bench.wav]
  docker exec flasktts python3 -m flasktts.tts.qwen3cpu.bench

The first job includes compiling; later jobs show the steady speed.
"""
import argparse
import time

import numpy as np
import soundfile as sf

from flasktts.config import Config
from flasktts.tts.qwen3cpu.runtime import SR, Runtime, physical_cpus
from flasktts.tts.qwen3tts import DEFAULT_REF_AUDIO, DEFAULT_REF_TEXT, Qwen3TTS

TEXT = (
    "The old lighthouse stood at the end of a narrow spit of land, its white paint faded to the color of bone. "
    "For more than a century it had warned ships away from the reef, and the keepers who lived there kept careful "
    "logs of every storm. One entry, written in a cramped and hurried hand, described a night when the waves rose "
    "higher than the lamp room and the whole tower seemed to sway. The keeper wrote that he had trimmed the wick "
    "every hour until dawn, because a light that fails for a single minute is no light at all. "
    "Today the lamp is automatic and the keepers are long gone, but visitors still climb the spiral stairs. "
    "From the gallery you can see the reef as a pale line under the water, and on clear days the hills of the "
    "mainland, blue and distant. A small museum in the keeper's cottage holds the logbooks, a brass telescope, and "
    "a photograph of the last family to live there, standing stiffly in their Sunday clothes. "
    "Most people stay for an hour, take a few pictures, and drive back along the coast road. A few linger until "
    "sunset, when the lamp switches itself on and the beam sweeps slowly across the darkening sea, exactly as it "
    "has done every night for a hundred and twenty years."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text_file", nargs="?")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=Config.QWEN3_CPU_CHUNK_CHARS)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    text = open(a.text_file).read() if a.text_file else TEXT
    chunks = Qwen3TTS._chunk_text(text, a.chunk)
    print(f"{len(physical_cpus())} physical cores; {len(chunks)} chunks of ~{a.chunk} chars; model {Config.QWEN3_CPU_MODEL}")
    rt = Runtime(model_id=Config.QWEN3_CPU_MODEL, ref_audio=DEFAULT_REF_AUDIO, ref_text=DEFAULT_REF_TEXT,
                 batch=Config.QWEN3_CPU_BATCH, engine_cpus=Config.QWEN3_CPU_ENGINE_CPUS,
                 dec_cpus=Config.QWEN3_CPU_DEC_CPUS, dec_workers=Config.QWEN3_CPU_DEC_WORKERS)
    t0 = time.perf_counter()
    rt.start()
    print(f"startup {time.perf_counter() - t0:.0f} s", flush=True)
    try:
        for rep in range(a.reps):
            t0 = time.perf_counter()
            wavs, _ = rt.synth(f"bench{rep}", chunks)
            dt = time.perf_counter() - t0
            audio = np.concatenate(wavs)
            secs = len(audio) / SR
            print(f"job {rep}{' (includes compiling)' if rep == 0 else ''}: {secs:.1f} s audio in {dt:.1f} s = "
                  f"{secs / dt:.2f}x real time", flush=True)
        if a.out:
            sf.write(a.out, audio, SR)
            print(f"wrote {a.out}")
    finally:
        rt.stop()


if __name__ == "__main__":
    main()
