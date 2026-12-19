import json

import pytest

from stage import model_bench as mb


# ------------------------------------------------------------------------------------------------ a fake Ollama
class FakeOllama:
    """Answers /api/generate with `answer(body) -> text` and /api/ps with a fixed size; records every body."""

    def __init__(self, answer, size=700_000_000, fail=False):
        self.answer, self.size, self.fail, self.bodies, self.ps_calls = answer, size, fail, [], 0

    def post(self, url, body, timeout):
        assert url == "http://127.0.0.1:11434/api/generate"
        if self.fail:
            raise OSError("connection refused")
        self.bodies.append(body)
        return dict(response=self.answer(body), total_duration=1_000_000, load_duration=0, eval_count=3)

    def get(self, url, timeout):
        assert url == "http://127.0.0.1:11434/api/ps"
        self.ps_calls += 1
        return dict(models=[dict(name="m:1", model="m:1", size=self.size, size_vram=0)])


def first(body):                          # a model that always says "1", or the first option in constrained mode
    if body.get("format"):
        return json.dumps(dict(choice=body["format"]["properties"]["choice"]["enum"][0]))
    return "1"


def ticker():
    t = [0.0]

    def clock():
        t[0] += 0.5
        return t[0]
    return clock


# ------------------------------------------------------------------------------------------------ scenes
def test_seeded_scenes_are_stable():
    a, b = mb.make_scenes(12, seed=7), mb.make_scenes(12, seed=7)
    assert a == b and len(a) == 12
    assert mb.make_scenes(12, seed=8) != a


def test_every_scene_has_a_short_menu_with_a_required_unseen_clip():
    for s in mb.make_scenes(30, seed=0):
        assert 2 <= len(s["menu"]) <= 5 and len(set(s["menu"])) == len(s["menu"])
        assert s["required"] and set(s["required"]) <= set(s["menu"])
        assert not set(s["required"]) & set(s["scene"].values())          # unseen: not on screen
        assert "1." in s["prompt"] and s["menu"][0] in s["prompt"]


def test_scenes_put_the_required_clip_in_every_position_over_a_run():
    places = {s["menu"].index(r) for s in mb.make_scenes(40, seed=0) for r in s["required"]}
    assert places == set(range(5))


# ------------------------------------------------------------------------------------------------ metrics
def test_metrics_math():
    scenes = [dict(menu=["a", "b", "c", "d"], required=["c"]), dict(menu=["a", "b"], required=["b"]),
              dict(menu=["a", "b", "c", "d", "e"], required=["a", "e"]), dict(menu=["a", "b", "c", "d"], required=["d"])]
    picks = [1, 2, 1, None]                                    # positions, None = invalid
    lat = [1.0, 2.0, 3.0, 4.0]
    m = mb.metrics(scenes, picks, lat)
    assert m["n"] == 4 and m["valid"] == 3 and m["valid_rate"] == pytest.approx(0.75)
    assert m["first_rate"] == pytest.approx(2 / 3)                       # 2 of 3 valid answers are option 1
    assert m["first_chance"] == pytest.approx((1 / 4 + 1 / 2 + 1 / 5) / 3)
    assert m["first_bias"] == pytest.approx(m["first_rate"] / m["first_chance"])
    assert m["position_rates"] == pytest.approx([2 / 3, 1 / 3, 0, 0, 0])     # a model that always says "2" shows here
    assert m["required_rate"] == pytest.approx(2 / 3)                    # b in scene 2, a in scene 3
    assert m["required_chance"] == pytest.approx((1 / 4 + 1 / 2 + 2 / 5) / 3)
    assert m["latency_p50"] == pytest.approx(2.5) and m["latency_p95"] == pytest.approx(3.85)


def test_metrics_with_no_valid_answer_do_not_divide_by_zero():
    m = mb.metrics([dict(menu=["a", "b"], required=["a"])], [None], [1.0])
    assert m["valid_rate"] == 0.0 and m["first_rate"] is None and m["required_rate"] is None and m["first_bias"] is None


def test_percentile_is_linear_between_points():
    assert mb.percentile([5.0], 95) == 5.0 and mb.percentile([], 50) is None
    assert mb.percentile([1, 2, 3, 4, 5], 50) == 3 and mb.percentile([0, 10], 95) == pytest.approx(9.5)


# ------------------------------------------------------------------------------------------------ asking
def test_unconstrained_reads_the_pilots_answer_and_uses_few_threads_on_the_processor():
    f = FakeOllama(lambda body: "I pick 2")
    pick, raw = mb.ask_one(f.post, "m:1", dict(menu=["aurora", "metatron", "neon_grid"], prompt="P"), constrained=False, threads=2)
    assert pick == 2 and raw == "I pick 2"
    b = f.bodies[0]
    assert b["model"] == "m:1" and b["prompt"] == "P" and "format" not in b
    assert b["options"]["num_thread"] == 2 and b["options"]["num_gpu"] == 0 and b["options"]["temperature"] == 0.0


def test_constrained_mode_sends_an_enum_of_the_options_and_maps_the_answer_back():
    f = FakeOllama(lambda body: json.dumps(dict(choice="c")))
    pick, _ = mb.ask_one(f.post, "m:1", dict(menu=["a", "b", "c"], prompt="P", prompt_json="P as JSON"), constrained=True,
                         threads=2)
    assert pick == 3
    fmt = f.bodies[0]["format"]
    assert fmt["properties"]["choice"]["enum"] == ["a", "b", "c"] and fmt["required"] == ["choice"]
    assert "JSON" in f.bodies[0]["prompt"]


@pytest.mark.parametrize("text", ["not json", json.dumps(dict(choice="zzz")), json.dumps(dict(other=1)), "[]"])
def test_constrained_answers_outside_the_list_are_invalid(text):
    f = FakeOllama(lambda body: text)
    assert mb.ask_one(f.post, "m:1", dict(menu=["a", "b"], prompt="P"), constrained=True, threads=2)[0] is None


def test_run_model_counts_first_option_bias_and_memory():
    scenes = mb.make_scenes(10, seed=1)
    f = FakeOllama(first, size=640_000_000)
    r = mb.run_model("m:1", scenes, constrained=True, post=f.post, get=f.get, clock=ticker(), threads=2)
    assert r["model"] == "m:1" and r["constrained"] is True and r["error"] == ""
    assert r["valid_rate"] == 1.0 and r["first_rate"] == 1.0 and r["first_bias"] > 1.0
    assert r["peak_mem_gb"] == pytest.approx(0.64) and f.ps_calls >= 1
    assert r["latency_p50"] == pytest.approx(0.5)
    assert len(f.bodies) == 10 + 2                       # one warm-up, then a pick per scene, then one unload
    assert f.bodies[-1]["keep_alive"] == 0 and f.bodies[0]["prompt"] != scenes[0]["prompt"]
    assert len(r["picks"]) == 10


def test_a_missing_ollama_is_an_error_row_not_a_crash():
    f = FakeOllama(first, fail=True)
    r = mb.run_model("m:1", mb.make_scenes(3, seed=1), constrained=False, post=f.post, get=f.get, clock=ticker())
    assert "connection refused" in r["error"] and r["valid_rate"] is None


# ------------------------------------------------------------------------------------------------ output
def test_json_output_shape(tmp_path):
    f = FakeOllama(first)
    out = tmp_path / "bench.json"
    code = mb.main(["--models", "a:1,b:2", "--scenes", "4", "--constrained", "both", "--out", str(out)],
                   post=f.post, get=f.get, clock=ticker(), say=lambda s: None)
    assert code == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["scenes"] == 4 and d["seed"] == mb.SEED and d["threads"] == 2 and "machine" in d
    assert [(r["model"], r["constrained"]) for r in d["results"]] == [("a:1", True), ("b:2", True), ("a:1", False), ("b:2", False)]
    keys = {"model", "constrained", "n", "valid_rate", "first_rate", "first_chance", "first_bias", "required_rate",
            "required_chance", "position_rates", "latency_p50", "latency_p95", "peak_mem_gb", "error", "picks"}
    assert all(keys <= set(r) for r in d["results"])


def test_table_has_a_row_per_result():
    rows = [dict(model="a:1", constrained=True, n=4, valid_rate=1.0, first_rate=0.5, first_chance=0.2, first_bias=2.5,
                 required_rate=0.25, required_chance=0.4, latency_p50=0.4, latency_p95=0.9, peak_mem_gb=0.3, error=""),
            dict(model="b:2", constrained=False, n=4, valid_rate=None, first_rate=None, first_chance=None, first_bias=None,
                 required_rate=None, required_chance=None, latency_p50=None, latency_p95=None, peak_mem_gb=None, error="boom")]
    t = mb.table(rows)
    lines = t.splitlines()
    assert lines[0].startswith("| model") and len(lines) == 4
    assert "100%" in lines[2] and "2.5x" in lines[2] and "boom" in lines[3]


# ------------------------------------------------------------------------------------------------ the command line
def test_cli_parsing_defaults_and_options():
    o = mb.parse_args([])
    assert o.models == mb.CANDIDATES and o.scenes == mb.SCENES and o.constrained == "both" and o.threads == 2
    o = mb.parse_args(["--models", "x:1, y:2", "--scenes", "7", "--constrained", "off", "--threads", "4", "--seed", "3"])
    assert o.models == ["x:1", "y:2"] and o.scenes == 7 and o.constrained == "off" and o.threads == 4 and o.seed == 3
    assert mb.parse_args(["--constrained", "on"]).constrained == "on"
    with pytest.raises(SystemExit):
        mb.parse_args(["--constrained", "maybe"])


def test_the_command_is_registered_and_not_the_render_bench():
    from entheoloom import cli
    assert "model-bench" in cli.COMMANDS and "model-bench" in cli.COMMANDS["model-bench"].usage
    assert cli.COMMANDS["bench"].run is not cli.COMMANDS["model-bench"].run


def test_lean_candidates_are_small_and_documented():
    assert mb.LEAN_CANDIDATES and set(mb.LEAN_CANDIDATES) <= set(mb.CANDIDATES)
    for name in mb.LEAN_CANDIDATES:
        info = mb.MODEL_NOTES[name]
        assert info["size_gb"] < 1.0 and info["licence"]
