"""Where labcam keeps its defaults and its own files, from a checkout and from an installed wheel.

HeLab issues #12 (a wheel shipped no instrument defaults) and #13 (an installed labcam wrote its settings into
site-packages, shared with any other app that did the same). Needs no camera and no OpenCV.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from labcam import config  # noqa: E402

# Run in a fresh interpreter from `cwd`, with only `site` (an unpacked install) on its path: prints labcam's
# folders and its default instruments as JSON.
PROBE = """
import json, sys
sys.path.insert(0, sys.argv[1])
from labcam import config
print(json.dumps({"package": str(config.PACKAGE), "home": str(config.HOME), "local": str(config.LOCAL),
                  "user": str(config.user_folder()), "instruments": sorted(config.load().instruments)}))
"""


def probe(site: Path, cwd: Path, **env: str) -> dict:
    environment = {k: v for k, v in os.environ.items() if k != "LABCAM_HOME"}
    environment.update(env)
    out = subprocess.run([sys.executable, "-I", "-c", PROBE, str(site)], cwd=cwd, env=environment,
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def source_names() -> list[str]:
    return sorted(json.loads((ROOT / "labcam" / "config.json").read_text(encoding="utf-8"))["instruments"])


def test_defaults_are_inside_the_package() -> None:
    assert config.DEFAULTS == ROOT / "labcam" / "config.json"
    assert sorted(config.load(config.DEFAULTS).instruments) == source_names()
    assert len(source_names()) == 8


def test_a_checkout_keeps_its_files_beside_the_readme() -> None:
    if os.environ.get("LABCAM_HOME"):
        pytest.skip("LABCAM_HOME is set")
    assert config.HOME == ROOT
    assert config.LOCAL == ROOT / "config.local.json"


def unpack_wheel(tmp_path: Path) -> Path:
    """Builds labcam's wheel and unpacks it as an installer would (a wheel is a zip of site-packages' files)."""
    if importlib.util.find_spec("setuptools") is None:
        pytest.skip("setuptools isn't installed (CI installs it)")
    dist = tmp_path / "dist"
    subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-q", "-w", str(dist),
                    str(ROOT)], check=True)
    (wheel,) = dist.glob("labcam-*.whl")
    site = tmp_path / "site-packages"
    with zipfile.ZipFile(wheel) as z:
        z.extractall(site)
    return site


def test_an_installed_wheel_has_its_defaults_and_its_own_user_folder(tmp_path: Path) -> None:
    site = unpack_wheel(tmp_path)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    data = tmp_path / "xdg"
    found = probe(site, outside, XDG_DATA_HOME=str(data), LOCALAPPDATA=str(data))
    assert Path(found["package"]) == site / "labcam"
    assert found["instruments"] == source_names()  # all 8, from the wheel's own config.json
    assert found["home"] == found["user"]
    assert Path(found["home"]).name == "PiLabCam"
    assert site not in Path(found["home"]).parents and Path(found["home"]) != site


def test_labcam_home_names_another_folder(tmp_path: Path) -> None:
    site = unpack_wheel(tmp_path)
    mine = tmp_path / "mine"
    found = probe(site, tmp_path, LABCAM_HOME=str(mine))
    assert Path(found["home"]) == mine.resolve()
    assert Path(found["local"]) == mine.resolve() / "config.local.json"


def test_saving_creates_the_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "new" / "PiLabCam"
    monkeypatch.setattr(config, "LOCAL", folder / "config.local.json")
    config.load(config.DEFAULTS).save_setting("power_mode", "low")
    assert json.loads((folder / "config.local.json").read_text(encoding="utf-8")) == {"settings": {"power_mode": "low"}}


def test_saving_keeps_other_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "PiLabCam"
    monkeypatch.setattr(config, "LOCAL", folder / "config.local.json")
    folder.mkdir()
    (folder / "config.local.json").write_text(json.dumps({"source": "http://camera/stream"}), encoding="utf-8")
    cfg = config.load(config.DEFAULTS)
    cfg.save_setting("power_mode", "low")
    name = next(iter(cfg.instruments))
    cfg.set_corners(name, [(0, 0), (10, 0), (10, 10), (0, 10)])
    saved = json.loads((folder / "config.local.json").read_text(encoding="utf-8"))
    assert saved["source"] == "http://camera/stream"
    assert saved["settings"] == {"power_mode": "low"}
    assert name in saved["instruments"]


def test_user_folder_is_per_app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert config.user_folder().name == "PiLabCam"
    assert config.user_folder("Other") != config.user_folder()
