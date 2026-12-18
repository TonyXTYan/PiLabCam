"""Extract this app's settings from an explicitly selected legacy JSON backup.

This only stages a file for review. Normal app startup never reads the review file.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from . import config


_FIELDS = {
    "source": str, "mirror": bool, "analysis_hz": (int, float), "stream_fps": (int, float),
    "jpeg_quality": int, "average_frames": int, "instruments": dict, "locks": dict, "settings": dict,
}
REVIEW_NAME = "config.local.migration-review.json"


def extract(source: Path) -> dict:
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    selected = {}
    for name, value in data.items():
        if name not in _FIELDS:
            continue
        expected = _FIELDS[name]
        if type(value) not in (expected if isinstance(expected, tuple) else (expected,)):
            raise ValueError(f"invalid type for {name!r}")
        selected[name] = value
    if not selected:
        raise ValueError("no PiLabCam settings found in the selected file")

    # Reject non-finite numeric values anywhere, even for a dry run.
    json.dumps(selected, allow_nan=False)
    return selected


def stage(source: Path, folder: Path) -> Path:
    return write_review(extract(source), folder)


def write_review(selected: dict, folder: Path) -> Path:
    payload = json.dumps(selected, indent=2, allow_nan=False) + "\n"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / REVIEW_NAME
    # Exclusive creation protects previous reviews, including symlinks. App settings
    # can contain private addresses, so give only the current user access on POSIX.
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write(payload)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy_file", type=Path, help="path to a backup of the old config.local.json")
    parser.add_argument("--output-dir", type=Path, default=config.HOME,
                        help="folder for the review file (default: this app's active settings folder)")
    parser.add_argument("--write-review", action="store_true", help="write the staged file (default: dry run)")
    args = parser.parse_args()
    try:
        selected = extract(args.legacy_file)
        if not args.write_review:
            print(f"Dry run: {len(selected)} recognized settings sections; no files changed.")
            return
        target = write_review(selected, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not stage migration: {exc}\n")
    print(f"Staged {target}. No live settings changed; review before manually applying.")


if __name__ == "__main__":
    main()
