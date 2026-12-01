"""Engine._retire: swap-remove compaction must never drop a live request."""
import itertools
import random

import pytest
import torch

engine = pytest.importorskip("flasktts.tts.qwen3cpu.engine")


class Slots:
    """Just the state _retire touches; _move copies the bookkeeping lists/tensors."""
    _retire = engine.Engine._retire

    def __init__(self, n, B=8):
        self.n = n
        self.req = [f"r{i}" if i < n else None for i in range(B)]
        self.frames = [[i] for i in range(B)]
        self.live = torch.zeros(B, dtype=torch.bool)
        self.pos = torch.zeros(B, dtype=torch.long)
        self.step = torch.zeros(B, dtype=torch.long)

    def _move(self, j, s):
        self.req[s], self.frames[s] = self.req[j], self.frames[j]


@pytest.mark.parametrize("n", range(1, 8))
def test_retire_every_subset(n):
    for k in range(n + 1):
        for dead in itertools.combinations(range(n), k):
            e = Slots(n)
            before = set(e.req[:n])
            out = e._retire(list(dead))
            gone = {r for r, _ in out}
            assert gone == {f"r{s}" for s in dead}
            assert e.n == n - k
            assert set(e.req[:e.n]) == before - gone, (n, dead)


def test_retire_0_and_2_of_3():
    e = Slots(3)
    out = e._retire([0, 2])
    assert [r for r, _ in out] == ["r0", "r2"] and e.n == 1 and e.req[0] == "r1"
