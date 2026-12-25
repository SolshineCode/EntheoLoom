"""`entheoloom model --list / --pick NAME / --use NAME`, and one local model setting the co-pilot and the pilot share.

Nothing here downloads anything or starts a program (the World of test_model_setup stands in for the computer)."""
import json

import pytest

from entheoloom import cli
from entheoloom import model_setup as ms
from stage import localmodel as lm
from stage import model_bench as mb
from stage.settings import Settings

from test_model_setup import World

SMALL = "hf.co/LiquidAI/LFM2-700M-GGUF:Q4_K_M"


def test_the_list_has_every_benchmarked_candidate_with_size_licence_and_verdict():
    rows = ms.candidates()
    assert [r["model"] for r in rows] == list(mb.MODEL_NOTES)
    assert rows[0]["model"] == lm.DEFAULT_MODEL and rows[0]["default"]
    for r in rows:
        assert r["size_gb"] > 0 and r["licence"] and r["verdict"] and r["short"], r
    small = next(r for r in rows if r["model"] == SMALL)
    assert small["short"] == "LFM2-700M" and small["size_gb"] == 0.47 and "Lean" in small["verdict"]


def test_model_list_prints_the_table_and_fetches_nothing(capsys):
    assert cli.main(["model", "--list"]) == 0
    out = capsys.readouterr().out
    for r in ms.candidates():
        assert r["short"] in out and r["licence"] in out
    assert "0.47 GB" in out and "entheoloom model --pick" in out


def test_model_list_json(capsys):
    assert cli.main(["model", "--list", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [r["model"] for r in data["models"]] == list(mb.MODEL_NOTES)


@pytest.mark.parametrize("name", ["LFM2-700M", "lfm2-700m", SMALL])
def test_a_candidate_is_found_by_its_short_or_full_name(name):
    assert ms.resolve(name)["model"] == SMALL


def test_pick_says_size_and_licence_before_it_downloads():
    w = World()
    assert ms.setup(w.env(), model=SMALL, info=ms.resolve(SMALL)) == 0
    assert w.ran == [["C:/ollama.exe", "pull", SMALL]]
    t = w.text()
    assert "0.47 GB" in t and "LFM Open License v1.0" in t and "https://huggingface.co/LiquidAI/LFM2-700M-GGUF" in t
    assert t.index("0.47 GB") < t.index("Downloading")
    assert "--use" in t                                    # how to make the co-pilot use it


def test_pick_of_an_unknown_name_is_refused_with_the_list(capsys):
    assert cli.main(["model", "--pick", "nonsense-model"]) == 2
    err = capsys.readouterr()
    assert "entheoloom model --list" in err.err + err.out


def test_pick_runs_the_same_setup_with_the_candidate(monkeypatch):
    seen = {}
    monkeypatch.setattr(ms, "setup", lambda **k: seen.update(k) or 0)
    assert cli.main(["model", "--pick", "LFM2-700M", "--check"]) == 0
    assert seen["model"] == SMALL and seen["check"] is True and seen["info"]["size_gb"] == 0.47


def test_the_default_model_is_unchanged():
    assert lm.DEFAULT_MODEL == "hf.co/LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M"


def test_use_records_the_choice_and_default_clears_it(tmp_path, capsys):
    assert cli.main(["model", "--use", "LFM2-700M", "--state", str(tmp_path)]) == 0
    assert Settings(tmp_path / "settings.json").get("local_model") == SMALL
    assert lm.chosen_model(tmp_path) == SMALL
    assert cli.main(["model", "--use", "default", "--state", str(tmp_path)]) == 0
    assert Settings(tmp_path / "settings.json").get("local_model") is None
    assert lm.chosen_model(tmp_path) == lm.DEFAULT_MODEL


def test_use_waits_until_the_show_is_closed(tmp_path, monkeypatch, capsys):
    """A running Stage writes its own copy of the settings and would undo the choice."""
    monkeypatch.setattr(cli, "_running", lambda state: (dict(pid=1), True))
    assert cli.main(["model", "--use", "LFM2-700M", "--state", str(tmp_path)]) == 1
    assert "stop" in capsys.readouterr().err and not (tmp_path / "settings.json").exists()


def test_a_bad_setting_reads_as_the_default(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps(dict(local_model="bad name with spaces")), encoding="utf-8")
    assert lm.chosen_model(tmp_path) == lm.DEFAULT_MODEL


def test_play_takes_the_setting_when_no_local_model_is_named(tmp_path):
    from stage import app
    s = Settings(tmp_path / "settings.json")
    s.update(local_model=SMALL)
    a = app.parse_args(["--state", str(tmp_path)])
    app.apply_local_model_setting(a, s)
    assert a.local_model == SMALL
    a = app.parse_args(["--state", str(tmp_path), "--local-model", "qwen3:1.7b"])
    app.apply_local_model_setting(a, s)
    assert a.local_model == "qwen3:1.7b"                   # the command line wins


def test_demo_pilot_takes_the_setting_when_no_model_is_named(tmp_path):
    from stage import demo_pilot as dp
    Settings(tmp_path / "settings.json").update(local_model=SMALL)
    assert dp.pilot_model(dp.parse_args(["--clips", "a", "--out", "x.mp4"]), tmp_path) == SMALL
    assert dp.pilot_model(dp.parse_args(["--clips", "a", "--out", "x.mp4", "--model", "m:1"]), tmp_path) == "m:1"


def test_model_bench_takes_one_model_with_model(monkeypatch):
    o = mb.parse_args(["--model", SMALL])
    assert o.models == [SMALL]
    o = mb.parse_args(["--model", SMALL, "--model", "gemma3:270m"])
    assert o.models == [SMALL, "gemma3:270m"]
    assert mb.parse_args([]).models == list(mb.CANDIDATES)
