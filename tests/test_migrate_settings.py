"""A mixed legacy file can be staged without connecting to instruments or overwriting settings."""

import json
import os
from pathlib import Path
import subprocess
import sys

from labcam import config
from labcam.migrate_settings import REVIEW_NAME, stage

import pytest


def test_stage_mixed_legacy_file_via_cli(tmp_path, monkeypatch):
    original = {"source": "http://camera.local/stream", "settings": {"power_mode": "low"},
                "lock": {"kp": 0.5}, "ui": {"show_plots": False}, "ignored": {"value": 1}}
    expected = {k: original[k] for k in ("source", "settings")}

    legacy = tmp_path / "backup.json"
    legacy.write_text(json.dumps(original), encoding="utf-8")
    home = tmp_path / "app-home"
    home.mkdir()
    live = home / "config.local.json"
    live.write_text("{}", encoding="utf-8")
    cmd = [sys.executable, "-m", "labcam.migrate_settings", str(legacy)]
    env = {**os.environ, "LABCAM_HOME": str(home)}
    kwargs = dict(cwd=Path(__file__).resolve().parents[1], env=env, capture_output=True, text=True)
    result = subprocess.run(cmd, **kwargs)
    assert result.returncode == 0, result.stderr
    assert "Dry run" in result.stdout
    assert "camera.local" not in result.stdout
    assert not (home / REVIEW_NAME).exists()
    cmd.append("--write-review")
    result = subprocess.run(cmd, **kwargs)
    assert result.returncode == 0, result.stderr
    assert "No live settings changed" in result.stdout
    candidate = home / REVIEW_NAME
    assert json.loads(candidate.read_text(encoding="utf-8")) == expected
    assert json.loads(legacy.read_text(encoding="utf-8")) == original
    assert live.read_text(encoding="utf-8") == "{}"

    # A second run cannot replace the staged review.
    result = subprocess.run(cmd, **kwargs)
    assert result.returncode == 1
    assert json.loads(candidate.read_text(encoding="utf-8")) == expected

    # The actual app reads the intended overrides only after manual promotion.
    monkeypatch.setattr(config, "LOCAL", live)
    assert config.load().settings.get("power_mode") != "low"
    candidate.replace(live)
    assert config.load().source == original["source"]
    assert config.load().settings["power_mode"] == "low"


@pytest.mark.parametrize("invalid", ["{", "[]", '{"unrelated": 1}', '{"settings": 7}'])
def test_bad_source_does_not_create_candidate(tmp_path, invalid):
    legacy = tmp_path / "legacy.json"
    legacy.write_text(invalid, encoding="utf-8")
    home = tmp_path / "home"
    with pytest.raises(ValueError):
        stage(legacy, home)
    assert not (home / REVIEW_NAME).exists()
