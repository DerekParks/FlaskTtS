import gc
import json
import os
import traceback
from contextlib import contextmanager

import torch
from huey.signals import SIGNAL_COMPLETE, SIGNAL_ERROR
from huey.utils import Error

from flasktts.app import huey, mqtt_client
from flasktts.config import Config
from flasktts.tasks.ffmpeg import convert_wav_to_mp3
from flasktts.tts.kokorotts import KokoroTTSHighlander
from flasktts.tts.qwen3tts import Qwen3TTSHighlander
from flasktts.tts.qwen3cpu_tts import Qwen3CpuTTSHighlander
from flasktts.tts.style2tts import Style2TTSHighlander


def _free_memory():
    """Release PyTorch cached memory back to the OS."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextmanager
def _unloaded_after(highlander):
    """Drops the highlander's model, and with it its GPU memory, when the block exits."""
    try:
        yield
    except BaseException as err:
        traceback.clear_frames(err.__traceback__)
        raise
    finally:
        highlander.release()
        _free_memory()


def get_tasks_pending_failed_complete_running() -> tuple[
    list[str], list[str], list[str], list[str]
]:
    """Get all tasks in the Huey task queue.

    Returns:
        tuple[list[str], list[str], list[str], list[str]]: Tuple of lists of pending, failed, completed, and running tasks

    """

    pending_tasks = huey.pending()
    found_keys = huey.all_results().keys()

    failed = []
    completed = []
    running = []
    for id in found_keys:
        result = huey.get(id, peek=True)
        if isinstance(result, Error):
            failed.append(id)
        elif isinstance(result, str) and "gpu-lock" not in id:
            completed.append(id)
        elif id == "gpu-lock-running":
            running.append(result)

    return pending_tasks, failed, completed, running


@huey.on_startup()
def startup():
    """Huey startup function. Revokes any failed or running tasks and flushes the GPU lock."""
    huey.flush_locks("gpu-lock")
    _, failed, _, running = get_tasks_pending_failed_complete_running()
    for task_id in failed + running:
        huey.revoke_by_id(task_id)
        huey.get(task_id, peek=False)
    huey.get("gpu-lock-running", peek=False)


@huey.task(context=True)
@huey.lock_task("gpu-lock")
def style2_tts_task(text: str, task=None):
    """Huey task for Style2TTS text-to-speech conversion.

    Args:
        text (str): Text to convert to speech
        task (Huey task): Huey task object, will be passed by Huey (default: None)

    """
    huey.put("gpu-lock-running", task.id)
    try:
        with _unloaded_after(Style2TTSHighlander):
            output_wav = Style2TTSHighlander.get_instance().synth_text(text, task.id)
        output_mp3 = convert_wav_to_mp3(output_wav)
        return os.path.abspath(output_mp3)
    finally:
        _free_memory()
        huey.get("gpu-lock-running", peek=False)


@huey.task(context=True)
@huey.lock_task("gpu-lock")
def kokoro_tts_task(text: str, voice: str, quote_voice: str | None = None, task=None):
    """Huey task for Kokoro text-to-speech conversion.

    Args:
        text (str): Text to convert to speech
        voice (str): Voice to use for synthesis, None for the default voice
        quote_voice (str): Voice for quoted speech, None to read everything in ``voice``
        task (Huey task): Huey task object, will be passed by Huey (default: None)

    """
    huey.put("gpu-lock-running", task.id)
    try:
        output_wav = KokoroTTSHighlander.get_instance().synth_text(
            text, task.id, voice, quote_voice=quote_voice
        )
        output_mp3 = convert_wav_to_mp3(output_wav)
        return os.path.abspath(output_mp3)
    finally:
        _free_memory()
        huey.get("gpu-lock-running", peek=False)


@huey.task(context=True)
@huey.lock_task("gpu-lock")
def qwen3_tts_task(text: str, task=None):
    """Huey task for Qwen3-TTS text-to-speech conversion (voice-cloned).

    Args:
        text (str): Text to convert to speech
        task (Huey task): Huey task object, will be passed by Huey (default: None)

    """
    huey.put("gpu-lock-running", task.id)
    try:
        with _unloaded_after(Qwen3TTSHighlander):
            output_wav = Qwen3TTSHighlander.get_instance().synth_text(text, task.id)
        output_mp3 = convert_wav_to_mp3(output_wav)
        return os.path.abspath(output_mp3)
    finally:
        _free_memory()
        huey.get("gpu-lock-running", peek=False)


@huey.task(context=True)
@huey.lock_task("gpu-lock")
def qwen3_cpu_tts_task(text: str, task=None):
    """Huey task for Qwen3-TTS on the CPU (voice-cloned, batched engine).

    The runtime stays loaded between jobs unless QWEN3_CPU_KEEP_LOADED is false.

    Args:
        text (str): Text to convert to speech
        task (Huey task): Huey task object, will be passed by Huey (default: None)

    """
    huey.put("gpu-lock-running", task.id)
    try:
        if Config.QWEN3_CPU_KEEP_LOADED:
            output_wav = Qwen3CpuTTSHighlander.get_instance().synth_text(text, task.id)
        else:
            with _unloaded_after(Qwen3CpuTTSHighlander):
                output_wav = Qwen3CpuTTSHighlander.get_instance().synth_text(text, task.id)
        output_mp3 = convert_wav_to_mp3(output_wav)
        return os.path.abspath(output_mp3)
    finally:
        huey.get("gpu-lock-running", peek=False)


@huey.task()
def cleanup():
    """Huey task to clean up old task results."""
    _cleanup_workdir_files()
    huey.flush()


@huey.task()
def cleanup_task(task_id: str):
    """Huey task to clean up a specific task result.

    Args:
        task_id (str): Task ID to clean up

    """
    _cleanup_workdir_files(task_id)
    huey.get(task_id, peek=False)


def _cleanup_workdir_files(task_id=None):
    """Remove generated files from the workdir, optionally filtered by task_id."""
    workdir = Config.TTS_WORKDIR
    if not os.path.exists(workdir):
        return
    for entry in os.listdir(workdir):
        path = os.path.join(workdir, entry)
        if task_id and task_id not in entry:
            continue
        if os.path.isfile(path):
            os.remove(path)
        elif os.path.isdir(path):
            for f in os.listdir(path):
                os.remove(os.path.join(path, f))
            os.rmdir(path)


@huey.signal(SIGNAL_COMPLETE)
def task_complete(signal, task):
    print(f"Task {task.id} completed")
    cleanup_task.schedule(args=(task.id,), delay=Config.CLEANUP_TASKS_AFTER_SEC)

    if mqtt_client:
        message = json.dumps({"type": "complete", "task_id": task.id})
        mqtt_client.publish(Config.MQTT_TOPIC, message)


@huey.signal(SIGNAL_ERROR)
def task_error(signal, task, exc=None):
    print(f"Task {task.id} failed, {exc}")
    cleanup_task.schedule(args=(task.id,), delay=Config.CLEANUP_TASKS_AFTER_SEC)

    if mqtt_client:
        message = json.dumps({"type": "error", "task_id": task.id})
        mqtt_client.publish(Config.MQTT_TOPIC, message)


if __name__ == "__main__":
    print(f"Number of huey tasks: {len(huey)}")
    huey.results()
