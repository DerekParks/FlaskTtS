"""Qwen3-TTS on the CPU: batched engine from the fpga-tts project (flasktts/tts/qwen3cpu).

Same voice and chunking as the GPU `qwen3` model, but every chunk of a job is generated in one continuous batch on the
CPU, with decoding overlapped in separate processes. Uses AVX-512 (bf16 + int8) where the CPU has it and an AVX2 path
(fp32 + int8) otherwise. The runtime stays loaded between jobs: compiling takes minutes on the first job.
"""
import os
import time

import librosa
import numpy as np
import soundfile as sf

from flasktts.config import Config
from flasktts.tts.qwen3tts import DEFAULT_REF_AUDIO, DEFAULT_REF_TEXT, Qwen3TTS
from flasktts.tts.qwen3cpu.runtime import SR, Runtime


class Qwen3CpuTTSHighlander:
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = Qwen3CpuTTS(Config.TTS_WORKDIR)
        return cls._instance

    @classmethod
    def release(cls):
        if cls._instance is not None:
            cls._instance.runtime.stop()
        cls._instance = None


class Qwen3CpuTTS:
    def __init__(self, output_dir: str, model_id: str | None = None, speech_rate: float | None = None):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.speech_rate = speech_rate if speech_rate is not None else Config.QWEN3_SPEECH_RATE
        self.model_id = model_id or Config.QWEN3_CPU_MODEL
        print(f"Starting Qwen3-TTS CPU runtime: {self.model_id}, batch {Config.QWEN3_CPU_BATCH}")
        t0 = time.perf_counter()
        self.runtime = Runtime(
            model_id=self.model_id,
            ref_audio=DEFAULT_REF_AUDIO,
            ref_text=DEFAULT_REF_TEXT,
            batch=Config.QWEN3_CPU_BATCH,
            engine_cpus=Config.QWEN3_CPU_ENGINE_CPUS,
            dec_cpus=Config.QWEN3_CPU_DEC_CPUS,
            dec_workers=Config.QWEN3_CPU_DEC_WORKERS,
        )
        self.runtime.start()
        print(f"Qwen3-TTS CPU runtime ready in {time.perf_counter() - t0:.0f} s")

    def synth_text(self, text: str, uuid: str) -> str:
        output_path = os.path.join(self.output_dir, f"{uuid}.wav")
        chunks = Qwen3TTS._chunk_text(text, Config.QWEN3_CPU_CHUNK_CHARS)
        if not chunks:
            raise ValueError("Empty text passed to synth_text")
        print(f"Qwen3-TTS CPU {uuid}: {len(chunks)} chunk(s), {sum(len(c) for c in chunks)} chars")
        t0 = time.perf_counter()
        wavs, (nframes, gen_s, truncated) = self.runtime.synth(uuid, chunks)
        audio = np.concatenate(wavs) if wavs else np.zeros(0, dtype=np.float32)
        if self.speech_rate != 1.0:
            audio = librosa.effects.time_stretch(audio, rate=self.speech_rate)
        sf.write(output_path, audio, SR)
        total = time.perf_counter() - t0
        secs = len(audio) / SR
        print(
            f"Qwen3-TTS CPU {uuid} complete: {secs:.1f}s audio in {total:.1f}s "
            f"({secs / total:.1f}x real time; codes {gen_s:.1f}s{f', {truncated} truncated' if truncated else ''})"
            f" -> {output_path}"
        )
        return output_path

    def cleanup(self, task_id=None):
        for file in os.listdir(self.output_dir):
            if task_id is None or task_id in file:
                os.remove(os.path.join(self.output_dir, file))
