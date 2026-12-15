"""`entheoloom model`: fetch the local model through Ollama. Nothing here downloads anything or starts a program."""
import pytest

from entheoloom import cli
from entheoloom import model_setup as ms
from stage import localmodel as lm

GB = 2 ** 30


class World:
    """Stands in for the computer: which programs exist, what Ollama has, how much room there is."""

    def __init__(self, ollama="C:/ollama.exe", have=(), running=True, disk=50 * GB, ram=16.0, pull_code=0, pull_adds=True):
        self.ollama, self.have, self.running, self.disk, self.ram = ollama, list(have), running, disk, ram
        self.pull_code, self.pull_adds, self.ran, self.said = pull_code, pull_adds, [], []

    def env(self):
        def tags():
            if not self.running:
                raise OSError("connection refused")
            return list(self.have)

        def run(argv):
            self.ran.append(list(argv))
            if self.pull_code == 0 and self.pull_adds:
                self.have.append(argv[-1])
            return self.pull_code
        return ms.Env(which=lambda name: self.ollama, tags=tags, run=run, disk_free=lambda: self.disk, ram_free=lambda: self.ram,
                      logical=lambda: 16, on_battery=lambda: False, say=self.said.append)

    def text(self):
        return "\n".join(self.said)


def test_it_says_what_it_fetches_and_under_which_licence_then_pulls_with_ollama():
    w = World()
    assert ms.setup(w.env()) == 0
    assert w.ran == [["C:/ollama.exe", "pull", lm.DEFAULT_MODEL]]
    t = w.text()
    assert lm.DEFAULT_MODEL in t and "Hugging Face" in t and "1.3 GB" in t
    assert "LFM Open License v1.0" in t and "https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF" in t
    assert "10 million US dollars" in t and "commercial" in t                 # the licence's main condition, as it reads
    assert t.index("LFM Open License") < t.index("Downloading")               # said before anything is fetched
    assert "Local model" in t and "ready" in t.lower()


def test_run_again_it_fetches_nothing():
    w = World(have=[lm.DEFAULT_MODEL])
    assert ms.setup(w.env()) == 0
    assert w.ran == [] and "already" in w.text()


def test_without_ollama_it_says_how_to_get_it_and_installs_nothing():
    w = World(ollama=None, running=False)
    assert ms.setup(w.env()) == 1
    assert w.ran == [] and "https://ollama.com/download" in w.text() and "entheoloom model" in w.text()


def test_ollama_installed_but_not_running_is_a_plain_message():
    w = World(running=False)
    assert ms.setup(w.env()) == 1
    assert w.ran == [] and "not running" in w.text() and "Traceback" not in w.text()


def test_too_little_disk_or_memory_stops_before_the_download():
    w = World(disk=1 * GB)
    assert ms.setup(w.env()) == 1 and w.ran == [] and "disk" in w.text()
    w = World(ram=4.5)
    assert ms.setup(w.env()) == 1 and w.ran == [] and "memory" in w.text()
    w = World(ram=4.5)
    assert ms.setup(w.env(), force=True) == 0 and len(w.ran) == 1             # --force: fetch it anyway (to use it later)


def test_another_model_can_be_chosen_and_gets_no_licence_claim():
    w = World()
    assert ms.setup(w.env(), model="qwen3:1.7b") == 0
    assert w.ran == [["C:/ollama.exe", "pull", "qwen3:1.7b"]]
    assert "LFM Open License" not in w.text() and "its own licence" in w.text() and "--local-model qwen3:1.7b" in w.text()


@pytest.mark.parametrize("bad", ["", "-rf", "a b", "x;y", "a" * 300, "http://evil/x", "--insecure"])
def test_a_strange_model_name_is_refused_before_anything_runs(bad):
    w = World()
    assert ms.setup(w.env(), model=bad) == 1 and w.ran == []


def test_a_failed_download_is_a_plain_message():
    w = World(pull_code=1)
    assert ms.setup(w.env()) == 1 and "did not finish" in w.text() and "again" in w.text()
    w = World(pull_adds=False)                                                # ollama said yes, but the model is not there
    assert ms.setup(w.env()) == 1

    def boom(argv):
        raise OSError("no such file")
    e = World().env()
    e = e._replace(run=boom)
    assert ms.setup(e) == 1


def test_check_only_downloads_nothing():
    w = World()
    assert ms.setup(w.env(), check=True) == 1 and w.ran == [] and "not on this computer" in w.text()
    w = World(have=[lm.DEFAULT_MODEL])
    assert ms.setup(w.env(), check=True) == 0 and w.ran == []


def test_the_command_is_listed_and_dispatches(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(ms, "setup", lambda env=None, **kw: seen.append(kw) or 0)
    assert cli.main(["model"]) == 0 and cli.main(["model", "--model", "x:1", "--check", "--force"]) == 0
    assert seen == [dict(model=lm.DEFAULT_MODEL, check=False, force=False), dict(model="x:1", check=True, force=True)]
    assert "model" in cli.COMMANDS and "entheoloom model" in cli.COMMANDS["model"].usage
    cli.main(["help"])
    assert "Fetch the co-pilot's local model" in capsys.readouterr().out
    cli.main(["help", "model"])
    out = capsys.readouterr().out
    assert "entheoloom model [--check]" in out and "never installs" in out and "Hugging Face" in out


def test_the_repository_ships_no_model_weights():
    from pathlib import Path
    root = Path(cli.__file__).resolve().parents[1]
    import subprocess
    files = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True).stdout.splitlines()
    assert files and not [f for f in files if f.lower().endswith((".gguf", ".safetensors", ".onnx", ".bin", ".pt", ".pth", ".ckpt"))]
