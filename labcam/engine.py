"""The watcher: takes the newest frame, runs the checks when due, draws the overlay, keeps state and logs."""

from __future__ import annotations

import collections
import os
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import logging
import math
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import history
from . import snap as snap_module
from . import locks as locks_module
from .align import Aligner
from . import region as regions
from . import relocate
from . import screens
from .config import HOME, Config, Corners
from .detectors import Detector, Dot, Image, Motion, Needle, Reading, TraceLevel
from .segments import SevenSegment
from .overlay import Item, Style, draw
from .source import FrameSource
from .wavemeter import Wavemeter

log = logging.getLogger("labcam.engine")

KINDS: dict[str, type[Detector]] = {
    "trace": TraceLevel,
    "needle": Needle,
    "dot": Dot,
    "motion": Motion,
    "wavemeter": Wavemeter,
    "segments": SevenSegment,
}
ALIGN_EVERY = 5.0  # s
# Power (Tony, 2026-11-01). Low power: OCR every 5 s instead of 0.5 s, 2 checks a second instead of 5, 5 frames
# decoded a second instead of 10. "auto" goes low after 10 min with no page in focus or 1 h with no input on a
# page, and back to full at the next focus or input; "full" and "low" stay so. "Low power now" goes low in auto
# until the next input.
OCR_EVERY = (0.5, 5.0)  # s between reads of each wavemeter field: full, low
LOW_ANALYSIS_HZ, LOW_STREAM_FPS = 2.0, 5.0
UNFOCUSED_LOW, IDLE_LOW = 600.0, 3600.0  # s
AUTOFIT_EVERY = 300.0  # s between fitting each screen's box to the screen itself (screens.py)
AUTOFIT_KINDS = ("trace", "needle", "dot")
AUTOFIT_ON_TIMER = False  # off until the fit is dependable live: on 2026-11-02 it misfitted left middle and scope dot
OCR_WORKERS = max(1, min(4, (os.cpu_count() or 2) - 1))  # cores for the wavemeter when reading every check
LOCK_SETTLE = 1.5  # s a loss (or unknown) must last before it shows
LOCK_AFTER = 10.0  # s
SURE_WINDOW = 10.0  # s of "how sure" summarised as median ± std
COVER_ACCEPT = 600.0  # s: surroundings changed this long become the usual ones
COVER_PAD = 10.0  # px around a moving area that still counts as in front of an instrument
RELOCATE_AFTER = 30.0  # s of changed surroundings, nobody moving, before looking for the instrument nearby
ANCHOR_EVERY = 60.0  # s between fresh anchors (relocate.py) while an instrument reads normally
ANCHORS = HOME / "anchors"  # the last anchor per instrument, for the check at start


def _ring(frame: Image, corners: Corners, size: tuple[int, int] = (64, 48)) -> Any:
    """The band around a region: the region grown by 25 % about its centre, straightened to `size`, grey,
    without its middle 80 % (the region itself), with its mean taken off so a change of light overall doesn't
    count. None if it falls outside the frame."""
    points = np.array(corners, np.float64)
    centre = points.mean(axis=0)
    outer = [(float(x), float(y)) for x, y in centre + (points - centre) * 1.25]
    h, w = frame.shape[:2]
    if min(min(p) for p in outer) < 0 or max(p[0] for p in outer) >= w or max(p[1] for p in outer) >= h:
        return None
    grey = cv2.cvtColor(cv2.resize(regions.cut(frame, regions.make(outer)), size), cv2.COLOR_BGR2GRAY).astype(np.float32)
    keep = np.ones(grey.shape, bool)
    dy, dx = int(size[1] * 0.1), int(size[0] * 0.1)
    keep[dy:-dy, dx:-dx] = False
    band = grey[keep]
    return band - band.mean()


class Engine:
    def __init__(self, config: Config, source: FrameSource) -> None:
        self.config = config
        self.source = source
        self.aligner = Aligner()
        self.detectors = {name: KINDS[inst.kind](inst) for name, inst in config.instruments.items()}
        self.readings: dict[str, Reading] = {}
        self.raw_readings: dict[str, Reading] = {}  # before the status debounce; locks read these
        self.covered: dict[str, str] = {}  # instrument → why it may be hidden this analysis
        self.align_paused = ""  # why alignment is paused now ("" when it runs)
        self.surround_change: dict[str, float] = {}
        self._usual_rings: dict[str, Any] = {}
        self._covered_since: dict[str, float] = {}
        self._anchors: dict[str, tuple[float, relocate.Anchor]] = {}  # instrument → (taken at, anchor)
        self._relocate_tried: dict[str, float] = {}
        self.regions: dict[str, regions.Region] = {}
        self.marks: dict[str, list[tuple[Any, ...]]] = {}
        self.overlay_jpeg: bytes | None = None
        self.plain_jpeg: bytes | None = None  # without the overlay, while plain_viewers > 0
        self.plain_viewers = 0
        self.raw_frame: Image | None = None
        self._recent_frames: collections.deque[Image] = collections.deque(maxlen=max(1, config.average_frames))
        self.frame_seq = 0
        self.changed = threading.Condition()
        self.timings: dict[str, float] = {}
        self.analysis_count = 0
        self._last_analysis = 0.0
        self._last_completed_analysis = 0.0  # observation time of the last completed analysis
        self._last_align = 0.0
        self._last_slow: dict[str, float] = {}
        # OCR (Tesseract, a process per read) on a pool of its own: one read at a time, each field every `every`
        # s; or, with `ocr_every_check` on, a read of each field at every check on up to OCR_WORKERS cores.
        self.ocr_every_check = bool(config.settings.get("ocr_every_check", False))
        self.power_mode = str(config.settings.get("power_mode", "auto"))  # auto, full, low
        self.style = Style(float(config.settings.get("overlay_font", 0.45)), int(config.settings.get("overlay_line", 1)))
        started = time.time()
        self._last_focused = started  # a page in focus said so
        self._last_input = started  # a page saw a key, click, scroll or move
        self._low_until_input = False  # "Low power now" in auto
        self.overlay_viewers = 0  # overlay streams open
        self.overlay_wanted_until = 0.0  # /frame.jpg asked: draw until then
        self.overlay_at = 0.0
        self._was_low = False
        self.autofit: dict[str, dict[str, Any]] = {}  # instrument → last fit: ok, why, at
        self._fit_proposals: dict[str, Corners] = {}
        self._last_autofit = time.time() - AUTOFIT_EVERY + 15  # first fits 15 s after start
        self._autofit_busy = threading.Event()
        self._ocr_pool = ThreadPoolExecutor(OCR_WORKERS, thread_name_prefix="labcam-ocr")
        self._ocr_busy: dict[str, int] = {}
        self._ocr_guard = threading.Lock()
        self._streaks: dict[str, tuple[str, float]] = {}
        self._history: dict[str, collections.deque[tuple[float, Reading]]] = {}
        self._sure: dict[str, collections.deque[tuple[float, float]]] = {}  # instrument or laser → (time, sure)
        self._startup_checked = False
        self._reference_wanted = not self._load_reference()
        self._stop = threading.Event()
        self.locks: dict[str, locks_module.Lock] = {}
        self._lock_streaks: dict[str, tuple[str, int, float]] = {}
        self.recorder = history.Recorder()
        self._thread = threading.Thread(target=self._run, name="labcam-engine", daemon=True)

    # Reference frame -----------------------------------------------------------------------------------

    def _load_reference(self) -> bool:
        path = HOME / "reference.jpg"
        if not path.exists():
            return False
        image = cv2.imread(str(path))
        if image is None:
            log.warning("reference.jpg unreadable; a new one will be taken")
            return False
        self.aligner.set_reference(image)
        return True

    def set_reference(self) -> str:
        """Makes the current frame the reference (the boxes are kept as drawn on it)."""
        frame = self.raw_frame
        if frame is None:
            return "no frame yet"
        cv2.imwrite(str(HOME / "reference.jpg"), frame)
        self.aligner.set_reference(frame)
        return "reference frame set"

    # Boxes ---------------------------------------------------------------------------------------------

    def snap(self, name: str) -> str:
        """Snaps the instrument's region to its screen's edges on the current frame (see snap.py)."""
        frame = self.raw_frame
        region = self.regions.get(name)
        if frame is None or region is None:
            return "no frame yet"
        inst = self.config.instruments[name]
        result = snap_module.snap(frame, region.corners, inst.options.get("background"))
        if not result.ok:
            return f"{name}: edges not found on every side (found {result.found} of {snap_module.SAMPLES}); kept as it was"
        self.set_corners(name, result.corners)
        return f"{name} snapped (moved up to {result.moved:.0f} px); check it, Edit region if it's off"

    def set_corners(self, name: str, corners: Corners) -> None:
        """`corners` in the current frame; stored in the reference frame's coordinates."""
        stored = self.aligner.for_box(name).back(corners)
        self.config.set_corners(name, stored)
        self.detectors[name].reset()
        # Its surroundings and anchor were the old box's.
        self._usual_rings.pop(name, None)
        self._covered_since.pop(name, None)
        self._anchors.pop(name, None)
        frame = self.raw_frame
        if frame is not None:  # set on the current frame: that's where the instrument is now
            self._take_anchor(name, frame, corners, time.time())
        log.info("region of %s set to %s (reference frame)", name, [(round(x), round(y)) for x, y in stored])

    # Loop ----------------------------------------------------------------------------------------------

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        seen = 0
        while not self._stop.is_set():
            started = time.monotonic()
            seq, _, jpeg = self.source.latest()
            if jpeg is not None and seq != seen:
                seen = seq
                try:
                    self._frame(jpeg)
                except Exception:
                    log.exception("frame %d failed", seq)
            fps = min(LOW_STREAM_FPS, self.config.stream_fps) if self.power()[0] else self.config.stream_fps
            wait = 1.0 / max(0.2, fps) - (time.monotonic() - started)
            self._stop.wait(max(0.01, wait))

    def _frame(self, jpeg: bytes) -> None:
        t0 = time.monotonic()
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            log.warning("undecodable frame (%d bytes)", len(jpeg))
            return
        if self.config.mirror:
            frame = cv2.flip(frame, 1)
        self.raw_frame = frame
        self._recent_frames.append(frame)
        self.timings["decode_ms"] = (time.monotonic() - t0) * 1000
        if self._reference_wanted:
            self.set_reference()
            self._reference_wanted = False
        now = time.time()
        low, why = self.power()
        if low != self._was_low:
            log.info("%s power: %s", "low" if low else "full", why)
            self._was_low = low
        hz = min(LOW_ANALYSIS_HZ, self.config.analysis_hz) if low else self.config.analysis_hz
        if now - self._last_analysis >= 1.0 / max(0.05, hz):
            self._last_analysis = now
            self._analyse(self._averaged(), now)
            self._last_completed_analysis = now
        overlay = self.overlay_viewers > 0 or now < self.overlay_wanted_until
        if not overlay and self.plain_viewers == 0:
            return  # nobody watching: no drawing or encoding
        t1 = time.monotonic()
        items = [
            Item(self.config.instruments[n].label, self.config.instruments[n].kind, self.regions[n].corners, r,
                 self.marks.get(n, []), int(self.config.instruments[n].option("label_dx", 0)))
            for n, r in self.readings.items()
            if n in self.regions
        ]
        alignment = self.aligner.current
        header = "ALIGNMENT LOST" if not alignment.ok else ("" if not alignment.note else "camera moved")
        encoded = None
        if overlay:
            image = draw(frame, items, header, self.style)
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.config.jpeg_quality])
            encoded = encoded if ok else None
            self.timings["draw_ms"] = (time.monotonic() - t1) * 1000
        plain = None
        if self.plain_viewers > 0:  # someone watches without the overlay: the frame as it is, un-mirrored
            done, plain_encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.config.jpeg_quality])
            plain = plain_encoded.tobytes() if done else None
        with self.changed:
            if encoded is not None:
                self.overlay_jpeg = encoded.tobytes()
                self.overlay_at = now
            self.plain_jpeg = plain
            self.frame_seq += 1
            self.changed.notify_all()

    # Boxes fitted to their screens ------------------------------------------------------------------------

    def _run_autofit(self, frame: Image, now_asked: bool) -> list[str]:
        try:
            return self.fit_boxes(frame, now_asked)
        except Exception:
            log.exception("auto-fit failed")
            return ["auto-fit failed (see the log)"]
        finally:
            self._autofit_busy.clear()

    def snap_drawn(self, corners: Corners) -> dict[str, Any]:
        """A drawn box's sides moved to the screen's edges near them (screens.snap_drawn), for the page to preview."""
        if not self._recent_frames:
            return {"error": "no frame yet"}
        snapped = screens.snap_drawn(self._averaged(), corners)
        return {"corners": [list(p) for p in snapped.corners], "sides": snapped.sides, "moved": snapped.moved}

    def fit_boxes(self, frame: Image | None = None, now_asked: bool = True) -> list[str]:
        """Fits each screen's box to the screen's own outline (screens.py). On the timer, a fit is applied once two
        fits in a row agree (within 3 px) and it moves the box by over 2 px, and not while something is in front
        or someone is moving; asked for ("Fit boxes now"), at once."""
        frame = frame if frame is not None else self._averaged() if self._recent_frames else None
        if frame is None:
            return ["no frame yet"]
        people = self.readings.get("people")
        if not now_asked and people is not None and people.values.get("present") != "no":
            return ["someone is moving: not fitting now"]
        said = []
        for name, inst in list(self.config.instruments.items()):
            if inst.kind not in AUTOFIT_KINDS or not inst.option("auto_box", True) or name not in self.regions:
                continue
            if not now_asked and name in self.covered:
                continue
            current = self.regions[name].corners
            found = screens.find(frame, current)
            self.autofit[name] = {"ok": found.ok, "why": found.why or f"fits (area {found.ratio:g}x the box's)",
                                  "at": time.time()}
            if not found.ok:
                self._fit_proposals.pop(name, None)
                said.append(f"{name}: kept as it is ({found.why})")
                continue
            moved = max(math.dist(a, b) for a, b in zip(current, found.corners))
            if moved <= 2:
                said.append(f"{name}: already fits")
                continue
            previous = self._fit_proposals.get(name)
            self._fit_proposals[name] = found.corners
            if not now_asked and (previous is None or max(math.dist(a, b) for a, b in zip(previous, found.corners)) > 3):
                said.append(f"{name}: fit found, applied if the next one agrees")
                continue
            self._fit_proposals.pop(name, None)
            log.info("%s: box fitted to its screen (moved up to %.0f px)", name, moved)
            self.set_corners(name, found.corners)
            said.append(f"{name}: fitted (moved up to {moved:.0f} px)")
        return said

    # Power --------------------------------------------------------------------------------------------

    def presence(self, focused: bool, active: bool) -> None:
        """A page's heartbeat: whether it's in focus, and whether it saw input since its last one."""
        now = time.time()
        if focused:
            self._last_focused = now
        if active:
            self._last_input = now
            self._low_until_input = False

    def low_power_now(self) -> None:
        self._low_until_input = True

    def power(self) -> tuple[bool, str]:
        """(low power?, why)."""
        if self.power_mode == "full":
            return False, "kept at full speed"
        if self.power_mode == "low":
            return True, "kept at low power"
        now = time.time()
        if self._low_until_input:
            return True, "low power now: until input on the page"
        if now - self._last_focused > UNFOCUSED_LOW:
            return True, f"no page in focus for {now - self._last_focused:.0f} s"
        if now - self._last_input > IDLE_LOW:
            return True, f"no input on a page for {now - self._last_input:.0f} s"
        return False, "a page is in use"

    def _averaged(self) -> Image:
        """The mean of the last `average_frames` decoded frames: camera noise and a single odd frame fade, while a
        flickering or oscillating trace smears into the band it covers (which is how it should read)."""
        frames = [f for f in self._recent_frames if f.shape == self._recent_frames[-1].shape]
        if len(frames) == 1:
            return frames[0]
        return np.mean(np.stack(frames), axis=0).round().astype(np.uint8)

    def _analyse(self, frame: Image, now: float) -> None:
        t0 = time.monotonic()
        # Not while someone is moving (Tony, 2026-11-03): a person in view brings matches of their own, and a
        # box would follow them. Checked again at the next analysis, so it runs as soon as the room is quiet.
        self.align_paused = "someone is moving" if self._someone_moving() else ""
        if now - self._last_align >= ALIGN_EVERY and not self.align_paused:
            self._last_align = now
            self.aligner.update(frame)
            with self.config.lock:
                # The movement detector's area is most of the view: it follows the frame's transform. A box
                # covered at the last analysis keeps its transform: what's around it is hidden.
                moved = [name for name, inst in self.config.instruments.items()
                         if inst.kind != "motion" and name not in self.covered
                         and self.aligner.refine(name, inst.corners)]
            if self.aligner.moved:
                moved = list(self.config.instruments)
            for name in moved:  # the usual surroundings were seen from the old place
                self._usual_rings.pop(name, None)
                self._covered_since.pop(name, None)
            self.timings["align_ms"] = (time.monotonic() - t0) * 1000
        alignment = self.aligner.current
        with self.config.lock:
            instruments = dict(self.config.instruments)
        self.regions = {name: regions.make(self.aligner.for_box(name).move(inst.corners))
                        for name, inst in instruments.items()}
        for name, detector in self.detectors.items():
            if isinstance(detector, Motion):
                own = self.regions[name]
                detector.ignore = [own.unmap(r.corners) for n, r in self.regions.items() if n != name]
        if not self._startup_checked and alignment.ok:
            # Moved while labcam was off: each instrument looked for once, from its last saved anchor. (Not from the
            # reference frame: it's stale for any box moved since it was taken, and would move that box again.)
            self._startup_checked = True
            for name, inst in instruments.items():
                path = ANCHORS / f"{name}.npz"
                saved = relocate.load(path) if inst.kind != "motion" and path.exists() else None
                if saved is not None:
                    self._relocate(frame, name, now, saved, startup=True)
            self.regions = {name: regions.make(self.aligner.for_box(name).move(inst.corners))
                            for name, inst in self.config.instruments.items()}
        # Movement first: the other instruments use it to tell when someone is in front of them.
        order = sorted(self.detectors.items(), key=lambda item: not isinstance(item[1], Motion))
        self.covered = {}
        for name, detector in order:
            if not isinstance(detector, Motion):
                why = self._cover(frame, name)
                if why:
                    self.covered[name] = why
            if isinstance(detector, Wavemeter):
                # OCR is slow: it runs on its own thread, one field at a time, so the overlay keeps moving.
                low, _ = self.power()
                fast = self.ocr_every_check and not low
                every = self.config.instruments[name].option("every_low" if low else "every", OCR_EVERY[low])
                due = fast or now - self._last_slow.get(name, 0.0) >= every
                with self._ocr_guard:
                    busy = sum(self._ocr_busy.values())
                    free = busy < OCR_WORKERS and self._ocr_busy.get(name, 0) < max(1, OCR_WORKERS // 2) if fast \
                        else busy == 0
                    if due and free:
                        self._last_slow[name] = now
                        self._ocr_busy[name] = self._ocr_busy.get(name, 0) + 1
                        self._ocr_pool.submit(self._run_slow, name, detector, frame, self.regions[name])
                continue
            self._run_detector(name, detector, frame, self.regions[name])
        self.analysis_count += 1
        self.timings["analysis_ms"] = (time.monotonic() - t0) * 1000
        if AUTOFIT_ON_TIMER and now - self._last_autofit >= AUTOFIT_EVERY and not self._autofit_busy.is_set():
            self._last_autofit = now
            self._autofit_busy.set()
            threading.Thread(target=self._run_autofit, args=(frame, False), name="labcam-autofit", daemon=True).start()
        self._update_locks()
        self.recorder.record(now, self.config.instruments, self.readings, self.locks)

    def _someone_moving(self) -> bool:
        people = self.readings.get("people")
        return people is not None and people.values.get("present") == "yes"

    def _cover(self, frame: Image, name: str) -> str:
        """Why the instrument may be hidden right now ("" if it isn't): movement over its region, or its
        surroundings (the frame around the screen, which doesn't change by itself) unlike the reference's."""
        region = self.regions[name]
        polygon = np.array(region.corners, np.float32)
        area = max(1.0, abs(cv2.contourArea(polygon)))
        for mark in self.marks.get("people", []) if self.readings.get("people", None) else []:
            if mark[0] != "loop":
                continue
            box = np.array(mark[1], np.float32)
            x0, y0 = box.min(axis=0) - COVER_PAD
            x1, y1 = box.max(axis=0) + COVER_PAD
            clipped = polygon.copy()
            clipped[:, 0] = clipped[:, 0].clip(x0, x1)
            clipped[:, 1] = clipped[:, 1].clip(y0, y1)
            if abs(cv2.contourArea(clipped)) / area > 0.15:
                return "movement in front"
        # Compared with this instrument's usual surroundings: a running average of its band, updated while
        # nothing is in front, so slow changes (light, a cable moved for good) don't count but a hand does.
        inst = self.config.instruments[name]
        ring = _ring(frame, region.corners)
        if ring is None:
            return ""
        usual = self._usual_rings.get(name)
        if usual is None:
            self._usual_rings[name] = ring
            return ""
        change = float(np.mean(np.abs(ring - usual)))
        self.surround_change[name] = round(change, 1)
        now = time.time()
        if change > inst.option("cover_change", 15.0):
            since = self._covered_since.setdefault(name, now)
            if now - since > COVER_ACCEPT:
                log.info("%s: surroundings changed for %.0f min; taking them as the new usual", name, COVER_ACCEPT / 60)
                self._usual_rings[name] = ring
                self._covered_since.pop(name, None)
                return ""
            if now - since > RELOCATE_AFTER and self._relocate(frame, name, now):
                return "moved: its box followed it"
            return f"its surroundings changed ({change:.0f}): something in front?"
        self._covered_since.pop(name, None)
        self._usual_rings[name] = 0.95 * usual + 0.05 * ring
        taken = self._anchors.get(name)
        reading = self.readings.get(name)
        if (taken is None or now - taken[0] > ANCHOR_EVERY) and reading is not None and reading.status != "unknown":
            self._take_anchor(name, frame, region.corners, now)
        return ""

    def _take_anchor(self, name: str, frame: Image, corners: Corners, now: float) -> None:
        fresh = relocate.anchor(frame, corners)
        if fresh is None:
            return
        self._anchors[name] = (now, fresh)
        try:
            relocate.save(fresh, ANCHORS / f"{name}.npz")
        except OSError as exc:
            log.debug("couldn't save %s's anchor: %s", name, exc)

    def _relocate(self, frame: Image, name: str, now: float, anchor: relocate.Anchor | None = None,
                  startup: bool = False) -> bool:
        """Looks for an instrument moved on its own (see relocate.py), at most every RELOCATE_AFTER while its
        surroundings stay changed and nobody is moving in the room, and once at start from its saved anchor
        (`anchor`); moves its box there when found clearly."""
        inst = self.config.instruments[name]
        if anchor is None:
            taken = self._anchors.get(name)
            if taken is not None:
                anchor = taken[1]
            elif (ANCHORS / f"{name}.npz").exists():  # none taken since start: the last one saved
                anchor = relocate.load(ANCHORS / f"{name}.npz")
        people = self.readings.get("people")
        if (anchor is None or not inst.option("relocate", True)
                or (not startup and now - self._relocate_tried.get(name, 0.0) < RELOCATE_AFTER)
                or (not startup and people is not None and people.values.get("present") != "no")):
            return False
        self._relocate_tried[name] = now
        corners = self.regions[name].corners
        found = relocate.find(anchor, frame, corners, int(inst.option("relocate_px", 60)))
        if found is None or not found.moved:
            if found is not None:
                log.debug("%s: not found elsewhere (best %.2f at %s, here %.2f, elsewhere %.2f)", name, found.score,
                          found.shift, found.here, found.other)
            return False
        dx, dy = found.shift
        # Shifted as it is, not snapped: a box drawn to leave out part of the screen (a menu column) stays so.
        log.warning("%s moved %+.0f, %+.0f px by itself (match %.2f, %.2f where it was): box moved with it", name,
                    dx, dy, found.score, found.here)
        self.set_corners(name, [(x + dx, y + dy) for x, y in corners])
        return True

    def _run_slow(self, name: str, detector: Detector, frame: Image, region: regions.Region) -> None:
        try:
            self._run_detector(name, detector, frame, region)
        finally:
            with self._ocr_guard:
                self._ocr_busy[name] -= 1

    def _run_detector(self, name: str, detector: Detector, frame: Image, region: regions.Region) -> None:
        t = time.monotonic()
        covered = self.covered.get(name, "")
        try:
            reading = detector.update(regions.cut(frame, region, detector.oversample))
            if covered and reading.status != "unknown":
                reading = dataclasses.replace(reading, status="unknown", text=f"covered? ({reading.text})",
                                              note=covered, confidence=0.0)
            self.marks[name] = region.map_marks(reading.marks, detector.oversample)
        except Exception as exc:
            note = f"{type(exc).__name__}: {exc}"
            previous_note = self.readings[name].note if name in self.readings else ""
            if note != previous_note:  # once per distinct error, not every analysis
                log.exception("%s failed", name)
            reading = Reading("unknown", "error", note=note)
        self.timings[f"{name}_ms"] = (time.monotonic() - t) * 1000
        if not isinstance(detector, (Wavemeter, Motion)):  # those vote and hold by themselves
            reading = self._smoothed(name, reading)
        self.raw_readings[name] = dataclasses.replace(reading)
        previous = self.readings.get(name)
        # A new status counts only once it has lasted `settle` seconds (default 1): a flickering signal keeps
        # its status, with a note, instead of flipping it and the log at every check.
        settle = self.config.instruments[name].option("settle", 1.0)
        now = time.time()
        streak_status, since = self._streaks.get(name, ("", now))
        if reading.status != streak_status:
            since = now
        self._streaks[name] = (reading.status, since)
        if previous is not None and reading.status != previous.status and now - since < settle:
            reading.note = (f"{reading.note}; " if reading.note else "") + f"{reading.status} for {now - since:.1f} s, still shown as {previous.status}"
            reading.status = previous.status
        if previous is None or previous.status != reading.status:
            level = logging.WARNING if reading.status == "off" else logging.INFO
            log.log(level, "%s: %s → %s (%s)%s", name, previous.status if previous else "start", reading.status,
                    reading.text, f"; {reading.note}" if reading.note else "")
        self.readings[name] = reading
        self._note_sure(name, reading.confidence)

    def _smoothed(self, name: str, reading: Reading) -> Reading:
        """The instrument's last `smooth` seconds (default 1) of checks voted on: the most common (status,
        shape) wins, its numbers are the medians of the checks that agree, and how sure is scaled by that
        agreement. A stray frame or misdetection is outvoted; a lasting change wins within the window."""
        now = time.time()
        window = self._history.setdefault(name, collections.deque())
        window.append((now, reading))
        span = self.config.instruments[name].option("smooth", 1.0)
        while window and now - window[0][0] > span:
            window.popleft()
        if len(window) == 1:
            return reading
        def key(r: Reading) -> tuple[str, Any]:
            return r.status, r.values.get("shape")
        counts = collections.Counter(key(r) for _, r in window)
        winner, votes = counts.most_common(1)[0]
        agreeing = [r for _, r in window if key(r) == winner]
        latest = agreeing[-1]
        values = dict(latest.values)
        for field, value in latest.values.items():
            numbers = [r.values.get(field) for r in agreeing]
            if isinstance(value, (int, float)) and all(isinstance(n, (int, float)) for n in numbers):
                values[field] = round(float(np.median(np.array(numbers, dtype=float))), 3)
        share = votes / len(window)
        values["agree"] = f"{votes}/{len(window)}"
        return dataclasses.replace(latest, values=values, confidence=round(latest.confidence * share, 2))

    def _note_sure(self, key: str, confidence: float) -> None:
        now = time.time()
        window = self._sure.setdefault(key, collections.deque())
        window.append((now, confidence))
        while now - window[0][0] > SURE_WINDOW:
            window.popleft()

    def sure_stats(self, key: str) -> dict[str, float] | None:
        """How sure, over the last SURE_WINDOW seconds: median and standard deviation."""
        window = self._sure.get(key)
        if not window:
            return None
        values = np.array([c for _, c in window])
        return {"median": round(float(np.median(values)), 2), "std": round(float(values.std()), 2), "n": len(values)}

    # Output --------------------------------------------------------------------------------------------

    def _update_locks(self) -> None:
        """Each laser's lock from its signs. `lost` and `unknown` count after LOCK_SETTLE seconds;
        `locked` only after every sign has held for LOCK_AFTER seconds, so a lock signal passing through a
        flat moment isn't taken for a lock."""
        now = time.time()
        moving = self._someone_moving()
        for laser, specs in self.config.locks.items():
            lock = locks_module.evaluate(specs, self.config.instruments, self.raw_readings)
            previous = self.locks.get(laser)
            hidden = [self.config.instruments[s.split(":")[0]].label for s in specs if s.split(":")[0] in self.covered]
            if lock.state == "unknown" and hidden and previous is not None and previous.state == "locked":
                # Someone in front: keep a lock last seen rather than call it unknown.
                lock = locks_module.Lock("locked", round(previous.confidence * 0.5, 2), lock.signs,
                                         held=f"locked before; now covered: {', '.join(hidden)}")
            elif lock.state == "lost" and (hidden or moving):
                # A failing sign while someone is moving or an instrument is covered may be them, not the laser
                # (Tony, 2026-11-03): unknown, and lost only once the room is quiet and nothing is covered.
                why = "; ".join(s.why for s in lock.signs if s.holds is False)
                lock = locks_module.Lock("unknown", 0.0, lock.signs, held=(
                    f"lost? can't tell while {'covered: ' + ', '.join(hidden) if hidden else 'someone is moving'}"
                    f" ({why})"))
            streak_state, streak, since = self._lock_streaks.get(laser, ("", 0, now))
            if lock.state == streak_state:
                streak += 1
            else:
                streak, since = 1, now
            self._lock_streaks[laser] = (lock.state, streak, since)
            if previous is None and lock.state == "locked":
                lock = locks_module.Lock("unknown", 0.0, lock.signs)  # locked only after LOCK_AFTER, from the start too
            if previous is not None and lock.state != previous.state:
                waiting = now - since < (LOCK_AFTER if lock.state == "locked" else LOCK_SETTLE)
                if waiting:
                    lock = locks_module.Lock(previous.state, previous.confidence, lock.signs)
            if previous is None or previous.state != lock.state:
                level = logging.WARNING if lock.state == "lost" else logging.INFO
                log.log(level, "%s %s (sure %.0f%%): %s", laser, lock.state.upper(), lock.confidence * 100, lock.summary)
            self.locks[laser] = lock
            self._note_sure("lock:" + laser, lock.confidence)

    def state(self) -> dict[str, Any]:
        alignment = self.aligner.current
        _, at, _ = self.source.latest()
        now = time.time()
        low, power_reason = self.power()
        fps = min(LOW_STREAM_FPS, self.config.stream_fps) if low else self.config.stream_fps
        hz = min(LOW_ANALYSIS_HZ, self.config.analysis_hz) if low else self.config.analysis_hz
        # Three expected sampling periods, with a 5 s grace for normal camera jitter.
        frame_limit = max(5.0, 3.0 / max(0.2, fps))
        analysis_limit = max(frame_limit, 3.0 / max(0.05, hz))
        frame_age = max(0.0, now - at) if at else None
        analysis_age = max(0.0, now - self._last_completed_analysis) if self._last_completed_analysis else None
        connected = self.source.connected
        stale_reason = (
            "camera disconnected" if not connected else
            "waiting for a camera frame" if frame_age is None else
            "camera frames stopped" if frame_age > frame_limit else
            "waiting for instrument analysis" if analysis_age is None else
            "instrument analysis stopped" if analysis_age > analysis_limit else ""
        )
        result = {
            "now": now,
            "source": {
                "url": self.source.source,
                "connected": connected,
                "error": self.source.error,
                "frames": self.source.frames_received,
                "last_frame_age": round(frame_age, 2) if frame_age is not None else None,
                "last_analysis_age": round(analysis_age, 2) if analysis_age is not None else None,
                "frame_stale_after": frame_limit,
                "analysis_stale_after": analysis_limit,
                "stale": bool(stale_reason),
                "stale_reason": stale_reason,
            },
            "alignment": {
                "ok": alignment.ok,
                "inliers": alignment.inliers,
                "shift": [round(v, 1) for v in alignment.shift],
                "angle": round(alignment.angle, 2),
                "note": alignment.note,
                "paused": self.align_paused,
            },
            "covered": self.covered,
            "surround_change": self.surround_change,
            "analyses": self.analysis_count,
            "locks": {
                laser: {"state": lock.state, "confidence": lock.confidence, "why": lock.summary,
                        "sure_10s": self.sure_stats("lock:" + laser),
                        "signs": [{"sign": s.name, "holds": s.holds, "why": s.why} for s in lock.signs]}
                for laser, lock in self.locks.items()
            },
            "timings_ms": {k: round(v, 1) for k, v in self.timings.items()},
            "ocr": {"every_check": self.ocr_every_check, "workers": OCR_WORKERS},
            "power": {"mode": self.power_mode, "low": low, "why": power_reason},
            "overlay": {"font": self.style.font, "line": self.style.line},
            "autofit": self.autofit,
            "instruments": {
                name: {
                    "label": inst.label,
                    "sure_10s": self.sure_stats(name),
                    "kind": inst.kind,
                    "corners": [[round(x, 1), round(y, 1)] for x, y in
                                (self.regions[name].corners if name in self.regions else inst.corners)],
                    "reading": {k: v for k, v in asdict(self.readings[name]).items() if k != "marks"}
                    if name in self.readings
                    else None,
                }
                for name, inst in self.config.instruments.items()
            },
        }
        if stale_reason:
            # Do not mutate the engine or saved history. Return an explicitly unknown
            # current status and keep the preceding observation separately for display.
            for lock in result["locks"].values():
                observed = dict(lock)
                observed["at"] = self._last_completed_analysis or None
                observed["age"] = analysis_age
                lock.update(state="unknown", confidence=0.0, why=stale_reason, sure_10s=None,
                            signs=[], last_observed=observed, stale=True)
            for instrument in result["instruments"].values():
                observed = instrument["reading"]
                if observed is not None:
                    instrument["last_observed"] = dict(observed, age=max(0.0, now - observed["at"]))
                instrument["reading"] = {"status": "unknown", "text": stale_reason, "values": {},
                                         "confidence": 0.0, "note": "", "at": None}
                instrument["sure_10s"] = None
                instrument["stale"] = True
        return result


def latest_csv(kind: str = "history") -> Path | None:
    found = [p for p in history.files(kind) if p.suffix == ".csv"]
    return found[-1] if found else None
