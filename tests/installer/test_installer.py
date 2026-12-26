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
FLOWS = [(ROOT / ".github" / "workflows" / f"{n}.yml").read_text(encoding="utf-8") for n in ("windows-installer", "ffmpeg-build", "ffmpeg-check")]


def test_every_download_is_pinned_over_https():
    for name, pin in json.loads((WIN / "pins.json").read_text(encoding="utf-8")).items():
        assert pin["url"].startswith("https://") and re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]), name
    assert len(re.findall(r"^[\w-]+==[\w.]+ \\$", LOCK, re.M)) == len(re.findall(r"--hash=sha256:[0-9a-f]{64}$", LOCK, re.M)) >= 15


def test_the_source_archive_matches_the_ffmpeg_that_is_shipped(tmp_path, monkeypatch):
    import sources
    rows = json.loads((WIN / "sources.json").read_text(encoding="utf-8"))
    assert all(r["url"].startswith("https://") and re.fullmatch(r"[0-9a-f]{64}", r["sha256"]) for r in rows)
    script = (WIN / "ffmpeg" / "build.sh").read_text(encoding="utf-8")
    unpacked = re.findall(r'unpack \w+ "([\w-]+-)\*"', script)
    assert sorted(unpacked) == sorted(re.match(r"[\w-]*?-(?=[\da-f]{3,}|\d+\.)", r["file"])[0] for r in rows)     # nothing built that is not published, and the reverse
    assert not re.search(r"curl|wget|git clone|pip install", script)
    lock = LOCK.split("\n#")[-1].split("\n", 1)[1]
    assert not re.search(r"^(av|imageio-ffmpeg)==", lock, re.M)                 # no second ffmpeg comes in with a package
    monkeypatch.setattr(sources.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"other"))
    with pytest.raises(SystemExit, match="SHA-256"):
        sources.main(["--out", str(tmp_path)])


def test_the_source_of_the_gpl_package_goes_with_the_setup_file():
    rows = json.loads((WIN / "sources_packages.json").read_text(encoding="utf-8"))
    assert all(r["url"].startswith("https://files.pythonhosted.org/") and re.fullmatch(r"[0-9a-f]{64}", r["sha256"]) for r in rows)
    version = re.search(r"^LinkPython-extern==([\w.]+) ", LOCK, re.M)[1]
    assert [r["file"] for r in rows] == [f"linkpython_extern-{version}.tar.gz"]
    text = (WIN / "licences" / "linkpython_extern.txt").read_text(encoding="utf-8")
    assert "GNU General Public License" in text and "Ableton AG" in text and version in text


def test_only_an_ffmpeg_made_from_the_pinned_sources_is_packed(tmp_path):
    (tmp_path / "licences").mkdir()
    (tmp_path / "licences" / "README.txt").write_text("made from something else")
    with pytest.raises(SystemExit, match="build ffmpeg again"):
        build.put_ffmpeg(tmp_path, tmp_path / "prog", tmp_path / "lic")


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


def test_the_hand_model_is_packed_where_stage_looks_for_it_with_its_licence(tmp_path, monkeypatch):
    from stage.livehands import model
    pin = json.loads((WIN / "pins.json").read_text(encoding="utf-8"))["hand_model"]
    assert (pin["url"], pin["sha256"]) == (model.URL, model.SHA256)
    monkeypatch.setattr(build, "fetch", lambda pin, folder: _write(folder / model.NAME, b"the file"))
    build.put_hand_model(pin, tmp_path / "prog", tmp_path, tmp_path / "lic")
    placed = tmp_path / "prog" / "app" / model.HERE.relative_to(ROOT)
    assert placed.read_bytes() == b"the file"
    text = (tmp_path / "lic" / "hand-landmarker" / "LICENSE.txt").read_text(encoding="utf-8")
    assert "Apache License" in text and "Version 2.0, January 2004" in text and "model card" in text and model.URL in text
    assert "put_hand_model(pins[" in (WIN / "build.py").read_text(encoding="utf-8")
    assert "mediapipe" not in LOCK.lower() and "opencv-python==" in LOCK            # OpenCV runs it: nothing else comes in
    import subprocess
    assert subprocess.run(["git", "ls-files", "*.task", "*.tflite"], cwd=str(ROOT), capture_output=True, text=True).stdout == ""      # never in the git history


def _write(path, data):
    path.write_bytes(data)
    return path


def test_the_setup_needs_no_administrator_and_never_deletes_silently():
    assert "PrivilegesRequired=lowest" in ISS and "PrivilegesRequiredOverridesAllowed" not in ISS
    deletes = re.findall(r'^Type: \w+; Name: "([^"]+)"', ISS, re.M)
    assert deletes and all(d in ("{app}\\app", "{app}\\python", "{app}\\ffmpeg", "{app}\\licences") for d in deletes)
    assert ISS.count("DelTree(") == 1 and "UninstallSilent()" in ISS and "MB_DEFBUTTON2" in ISS


def test_the_graphics_choice_is_a_box_for_this_program_that_can_be_undone():
    row = next(x for x in ISS.splitlines() if x.startswith("Root: "))
    assert "Tasks: fastgraphics" in row and "uninsdeletevalue" in row and "createvalueifdoesntexist" in row and 'ValueName: "{app}\\python\\python.exe"' in row
    assert ISS.count("\nRoot: ") == 1 and "HKLM" not in ISS


def test_the_workflow_can_only_read_and_pins_its_actions():
    for flow in FLOWS:
        assert "permissions:\n  contents: read" in flow and "secrets" not in flow and not re.search(r"\w+: write", flow)
        uses = re.findall(r"uses: (\S+)", flow)
        assert uses and all(re.fullmatch(r"[\w-]+/[\w-]+@[0-9a-f]{40}|\./\.github/workflows/ffmpeg-build\.yml", u) for u in uses), uses
        assert "gh release" not in flow and "action-gh-release" not in flow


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
