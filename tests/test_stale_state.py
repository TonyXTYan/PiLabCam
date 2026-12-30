"""A frozen or disconnected camera must not report old observations as live."""
import sys
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from labcam import config, engine, history, locks  # noqa: E402
from labcam.detectors import Reading  # noqa: E402
from labcam.source import FrameSource  # noqa: E402


@pytest.mark.parametrize("power_mode", ["full", "low"])
def test_camera_stall_disconnect_and_resume(tmp_path, monkeypatch, power_mode):
    monkeypatch.setattr(engine, "HOME", tmp_path)
    monkeypatch.setattr(engine, "ANCHORS", tmp_path / "anchors")
    monkeypatch.setattr(history, "DATA", tmp_path / "data")
    now = [1000.0]
    monkeypatch.setattr(engine.time, "time", lambda: now[0])
    inst = config.Instrument("top", "trace", "Top", config.rect_corners(0, 0, 40, 40), {})
    cfg = config.Config("synthetic", False, 5, 10, 90, 1, {"top": inst},
                        {"L": ["top:flat"]}, {"power_mode": power_mode})
    source = FrameSource("synthetic")
    source.connected = True
    watcher = engine.Engine(cfg, source)
    watcher._reference_wanted = False

    def analyse(_frame, at):
        watcher.readings["top"] = Reading("ok", "line", {"shape": "line"}, 0.9, at=at)
        watcher.locks["L"] = locks.Lock("locked", 0.9, [locks.Sign("top:flat", True, 0.9, "line")])

    monkeypatch.setattr(watcher, "_analyse", analyse)
    jpeg = cv2.imencode(".jpg", np.zeros((40, 40, 3), np.uint8))[1].tobytes()

    def observe():
        source._put(jpeg)
        watcher._frame(jpeg)

    observe()
    fresh = watcher.state()
    assert fresh["source"]["stale"] is False
    assert fresh["locks"]["L"]["state"] == "locked"
    assert fresh["instruments"]["top"]["reading"]["status"] == "ok"

    now[0] += 6
    stale = watcher.state()
    assert stale["source"]["connected"] is True
    assert stale["source"]["stale"] is True
    assert stale["locks"]["L"]["state"] == "unknown"
    assert stale["locks"]["L"]["confidence"] == 0
    assert stale["locks"]["L"]["last_observed"]["state"] == "locked"
    assert stale["instruments"]["top"]["reading"]["status"] == "unknown"
    assert stale["instruments"]["top"]["last_observed"]["values"] == {"shape": "line"}
    assert watcher.locks["L"].state == "locked"  # historical state is not mutated
    assert watcher.readings["top"].status == "ok"

    # A source can still receive fresh frames while instrument analysis is stalled.
    source._put(jpeg)
    analysis_stale = watcher.state()
    assert analysis_stale["source"]["last_frame_age"] == 0
    assert analysis_stale["source"]["stale_reason"] == "instrument analysis stopped"
    assert analysis_stale["locks"]["L"]["state"] == "unknown"

    source.connected = False
    assert watcher.state()["source"]["stale"] is True
    now[0] += 1
    source.connected = True
    observe()
    recovered = watcher.state()
    assert recovered["source"]["stale"] is False
    assert recovered["locks"]["L"]["state"] == "locked"

    # A deliberately slow configured cadence is allowed; receiving a frame
    # does not require a new analysis on every poll.
    cfg.analysis_hz = 0.1
    now[0] += 9
    source._put(jpeg)
    watcher._frame(jpeg)
    slow = watcher.state()
    assert slow["source"]["analysis_stale_after"] == 30
    assert slow["source"]["stale"] is False

    # A connection break makes status unknown immediately, even with recent data.
    source.connected = False
    failed = watcher.state()
    assert failed["source"]["stale"] is True
    assert failed["locks"]["L"]["state"] == "unknown"
    watcher._ocr_pool.shutdown()
