"""The mark for tests that need a real graphics card (tests/conftest.py): who gets skipped, and that people can find them."""
import re
from pathlib import Path
from types import SimpleNamespace

import conftest
import pytest

ROOT = Path(__file__).resolve().parents[1]
MARKED = re.compile(r'^@pytest\.mark\.real_card\("[^"\n]{10,}"\)\n(?:@.*\n)*def (test_\w+)', re.M)


def item(*why):
    return SimpleNamespace(get_closest_marker=lambda name: SimpleNamespace(args=why) if why and name == "real_card" else None)


def test_only_a_marked_test_on_software_opengl_is_skipped(monkeypatch):
    monkeypatch.setattr(conftest, "renderer", lambda: "llvmpipe (LLVM 23.1.7, 256 bits)")
    conftest.pytest_runtest_setup(item())
    with pytest.raises(pytest.skip.Exception, match="needs a real graphics card, this is llvmpipe .*: a limit"):
        conftest.pytest_runtest_setup(item("a limit of milliseconds"))
    for name in ("NVIDIA GeForce GTX 1650 Ti/PCIe/SSE2", "Intel(R) HD Graphics 4200", "AMD Radeon(TM) Graphics", ""):
        monkeypatch.setattr(conftest, "renderer", lambda name=name: name)
        conftest.pytest_runtest_setup(item("a limit of milliseconds"))


def test_an_unmarked_test_never_asks_for_the_renderer(monkeypatch):
    monkeypatch.setattr(conftest, "renderer", lambda: pytest.fail("asked"))
    conftest.pytest_runtest_setup(item())


def test_contributing_lists_exactly_the_marked_tests():
    marks, names = 0, set()
    for f in (ROOT / "tests").rglob("test_*.py"):
        if f != Path(__file__).resolve():
            text = f.read_text(encoding="utf-8")
            marks += text.count("mark.real_card")
            names |= set(MARKED.findall(text))
    part = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8").split("## Tests that need a real graphics card")[1]
    assert names == set(re.findall(r"`(test_\w+)`", part)) and marks == len(names), "each mark says why, and each test is listed"
