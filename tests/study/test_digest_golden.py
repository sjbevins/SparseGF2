"""Pinned digests of the fixtures: an encoding change that moves a digest and its reproduction alike (so that
test_reproduces_next_fixture still passes) is caught here. The values were computed by `digest.digest_folder` on the
fixtures as committed with version 1 of the encoding; new record kinds add bytes only for folders that hold them, so
these hex strings never change unless the encoding's version does. The graph digests (added to version 1 beside the
others, which they leave unchanged) are pinned the same way, per graph cache."""

import json
from pathlib import Path

import pytest

from sparsegf2.study import digest

DATA = Path(__file__).parent / "data"
GOLDEN = json.loads((DATA / "golden_digests.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("kind", ["next", "old", "theta", "mixture"])
def test_fixture_digests_are_pinned(kind):
    got = digest.digest_folder(DATA / f"{kind}_fixture")
    assert {name: c["digest"] for name, c in got["conditions"].items()} == GOLDEN[kind][
        "conditions"
    ]
    assert got["digest"] == GOLDEN[kind]["dataset"]
    assert {name: g["digest"] for name, g in got["graphs"].items()} == GOLDEN[kind]["graphs"]
    assert got["graphs"]
