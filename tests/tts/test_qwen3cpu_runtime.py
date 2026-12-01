from unittest.mock import patch

from flasktts.tts.qwen3cpu.runtime import parse_cpus, plan_layout


def test_parse_cpus():
    assert parse_cpus("0-3,8,10-11") == [0, 1, 2, 3, 8, 10, 11]


def test_layout_explicit_split():
    lay = plan_layout("0-7", "8-15")
    assert lay.engine == list(range(8))
    assert lay.decoders == [[8, 9, 10, 11], [12, 13, 14, 15]]
    assert not lay.shared


def test_layout_explicit_shared():
    lay = plan_layout("0-3", "0-3")
    assert lay.decoders == [[0, 1, 2, 3]] and lay.shared


@patch("flasktts.tts.qwen3cpu.runtime.physical_cpus", return_value=list(range(16)))
def test_layout_auto_big(_):
    lay = plan_layout()
    assert lay.engine == list(range(8))
    assert lay.decoders == [[8, 9, 10, 11], [12, 13, 14, 15]]
    assert not lay.shared


@patch("flasktts.tts.qwen3cpu.runtime.physical_cpus", return_value=[0, 1, 2, 3])
def test_layout_auto_small(_):
    lay = plan_layout()
    assert lay.engine == [0, 1, 2, 3] and lay.decoders == [[0, 1, 2, 3]] and lay.shared
