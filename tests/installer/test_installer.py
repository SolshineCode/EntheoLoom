"""installer/windows: the parts that can be checked without building anything."""
import io
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WIN = ROOT / "installer" / "windows"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WIN))
import build  # noqa: E402
import check_dlls  # noqa: E402

ISS = (WIN / "entheoloom.iss").read_text(encoding="utf-8")
LOCK = (WIN / "requirements.lock").read_text(encoding="utf-8")
FLOW = (ROOT / ".github" / "workflows" / "windows-installer.yml").read_text(encoding="utf-8")


def test_every_download_is_pinned_over_https():
    for name, pin in json.loads((WIN / "pins.json").read_text(encoding="utf-8")).items():
        assert pin["url"].startswith("https://") and re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]), name
    assert len(re.findall(r"^[\w-]+==[\w.]+ \\$", LOCK, re.M)) == len(re.findall(r"--hash=sha256:[0-9a-f]{64}$", LOCK, re.M)) >= 15


def test_the_source_archive_matches_the_ffmpeg_that_is_shipped(tmp_path, monkeypatch):
    import sources
    rows = json.loads((WIN / "sources.json").read_text(encoding="utf-8"))
    assert all(r["url"].startswith("https://") and re.fullmatch(r"[0-9a-f]{64}", r["sha256"]) for r in rows)
    names = {(r["folder"], r["file"]) for r in rows}
    shipped = json.loads((WIN / "pins.json").read_text(encoding="utf-8"))["ffmpeg"]["version"]
    assert ("ffmpeg-gyan", f"ffmpeg-{shipped}.tar.xz") in names and "av==18.1.1 " in LOCK      # a new av needs new sources
    assert all(any(f == folder and n.startswith(lib) for f, n in names) for folder in ("ffmpeg-gyan", "ffmpeg-pyav") for lib in ("ffmpeg", "x264", "x265"))
    monkeypatch.setattr(sources.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"other"))
    with pytest.raises(SystemExit, match="SHA-256"):
        sources.main(["--out", str(tmp_path)])


def test_the_lock_covers_what_doctor_calls_required():
    from entheoloom import cli
    for _mod, dist in cli.REQUIRED:
        assert dist.lower() + "==" in LOCK.lower(), dist


def test_a_wrong_checksum_ends_the_build(tmp_path, monkeypatch):
    monkeypatch.setattr(build.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"something else"))
    with pytest.raises(SystemExit, match="SHA-256"):
        build.fetch(dict(url="https://example.org/a.zip", sha256="0" * 64), tmp_path)
    with pytest.raises(SystemExit, match="https"):
        build.fetch(dict(url="http://example.org/a.zip", sha256="0" * 64), tmp_path)


def test_the_setup_needs_no_administrator_and_never_deletes_silently():
    assert "PrivilegesRequired=lowest" in ISS and "PrivilegesRequiredOverridesAllowed" not in ISS
    deletes = re.findall(r'^Type: \w+; Name: "([^"]+)"', ISS, re.M)
    assert deletes and all(d in ("{app}\\app", "{app}\\python", "{app}\\ffmpeg", "{app}\\licences") for d in deletes)
    assert ISS.count("DelTree(") == 1 and "UninstallSilent()" in ISS and "MB_DEFBUTTON2" in ISS


def test_the_workflow_can_only_read_and_pins_its_actions():
    assert "permissions:\n  contents: read" in FLOW and "secrets." not in FLOW and not re.search(r"\w+: write", FLOW)
    uses = re.findall(r"uses: (\S+)", FLOW)
    assert uses and all(re.fullmatch(r"[\w-]+/[\w-]+@[0-9a-f]{40}", u) for u in uses), uses
    assert "gh release" not in FLOW and "action-gh-release" not in FLOW


def test_the_trial_refuses_a_computer_that_is_not_a_build_machine():
    text = (WIN / "try_setup.py").read_text(encoding="utf-8")
    assert 'os.environ.get("CI") != "true"' in text and text.index('os.environ.get("CI") != "true"') < text.index("install(exe, shots)\n")


@pytest.mark.skipif(sys.platform != "win32", reason="needs a Windows program to read")
def test_the_checker_reads_real_imports_and_knows_what_windows_has(tmp_path):
    assert "kernel32.dll" in check_dlls.imports(sys.executable)
    assert check_dlls.is_windows("kernel32.dll") and check_dlls.is_windows("api-ms-win-crt-heap-l1-1-0.dll")
    assert not check_dlls.is_windows("msvcp140.dll") and not check_dlls.is_windows("vcruntime140.dll")
    (tmp_path / "a.dll").write_bytes(b"not a program")
    assert check_dlls.missing(tmp_path) == []
