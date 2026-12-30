"""History thinning must retain lock changes across CSV header changes."""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("cv2")
pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from labcam import history  # noqa: E402


def test_thinning_preserves_new_and_removed_laser(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "DATA", tmp_path)
    start = time.mktime(time.strptime("2026-01-01T12:00:00", "%Y-%m-%dT%H:%M:%S"))
    monkeypatch.setattr(history.time, "time", lambda: start + 90)

    def stamp(i):
        return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(start + i * 5))

    # Three successive configurations. B appears, loses lock for one sample,
    # recovers, then is removed. The regular sampling stride misses these events.
    for suffix, indices, include_b in (("", range(4), False),
                                       ("-2", range(4, 12), True),
                                       ("-3", range(12, 18), False)):
        with (tmp_path / f"history-2026-01-01{suffix}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time", "A", "A_sure", "A_why"] +
                            (["B", "B_sure", "B_why"] if include_b else []))
            for i in indices:
                writer.writerow([stamp(i), "locked", 1, ""] +
                                (["lost" if i == 6 else "locked", 1, ""] if include_b else []))

    full = history.series(1, max_points=100)
    assert full["rows"] == 18
    assert full["columns"]["B"][6:8] == ["lost", "locked"]
    thinned = history.series(1, max_points=2)
    assert thinned["rows"] == 18
    columns = thinned["columns"]
    assert columns["time"] == [stamp(i) for i in (0, 4, 6, 7, 9, 12)]
    assert columns["B"] == [None, "locked", "lost", "locked", "locked", None]
    assert columns["A"] == ["locked"] * 6
