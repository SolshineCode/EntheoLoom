"""stage.isf: reading ISF files. No GL."""
import json
import os

import pytest

from stage import effects as fx
from stage import isf
from stage import model as md

BODY = "void main() { gl_FragColor = IMG_THIS_PIXEL(inputImage) * level; }"


def head(**kw):
    return dict(ISFVSN="2", CREDIT="by a test", INPUTS=[dict(NAME="inputImage", TYPE="image"),
                                                        dict(NAME="level", TYPE="float", MIN=0, MAX=2, DEFAULT=1)], **kw)


def put(folder, name, h, body=BODY):
    p = folder / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("/*" + (h if isinstance(h, str) else json.dumps(h)) + "*/\n" + body, encoding="utf-8")
    return p


@pytest.fixture
def lib(tmp_path):
    yield tmp_path / "isf"
    isf.load(tmp_path / "nothing")


# ---- size expressions
@pytest.mark.parametrize("text, want", [
    ("$WIDTH", 1280), ("$WIDTH/4.0", 320), ("floor($HEIGHT*min((0.2+$q*0.1),1.0))", 288), ("max($WIDTH / 27.0, 3)", 1280 / 27),
    ("1 + 2 * 3 - -4", 11), ("7 % 4", 3), (640, 640), ("pow(2, 3)", 8), ("ceil(1.2)*.5", 1.0), ("10 - 3 - 2", 5), ("1e2", 100)])
def test_size_expression(text, want):
    assert isf.SizeExpr(text)(dict(WIDTH=1280, HEIGHT=720, q=2)) == pytest.approx(want)


@pytest.mark.parametrize("text", ["__import__('os')", "$WIDTH.real", "a", "1 +", "(1", "1)", "min(1)", "", "x" * 500, "(" * 200 + "1" + ")" * 200,
                                  "$WIDTH; 1", "2 ** 3", "[1]", "lambda: 1", None, True, "-" * 300 + "1"])
def test_size_expression_refuses(text):
    with pytest.raises(isf.IsfError):
        isf.SizeExpr(text)


def test_size_expression_that_cannot_be_worked_out_is_none():
    assert isf.SizeExpr("1/0")({}) is None
    assert isf.SizeExpr("sqrt(-1)")({}) is None
    assert isf.SizeExpr("pow(1e300, 9)")({}) is None


# ---- inputs become controls
def test_every_input_type(tmp_path):
    h = dict(ISFVSN="2", INPUTS=[
        dict(NAME="inputImage", TYPE="image"), dict(NAME="centerRadiusStart", TYPE="float", MIN=-1, MAX=3, DEFAULT=2),
        dict(NAME="on", TYPE="bool", DEFAULT=True), dict(NAME="bang", TYPE="event"),
        dict(NAME="mode", TYPE="long", VALUES=[0, 1, 2], LABELS=["a", "b", "c"], DEFAULT=1),
        dict(NAME="odd", TYPE="long", VALUES=[2, 4, 16], DEFAULT=4),
        dict(NAME="tint", TYPE="color", DEFAULT=[1, 0.5, 0, 1]), dict(NAME="center", TYPE="point2D", MIN=[0, 0], MAX=[1, 1], DEFAULT=[0.5, 0.25]),
        dict(NAME="fft", TYPE="audioFFT", MAX=256), dict(NAME="mix", TYPE="float")])
    s = isf.parse(put(tmp_path, "All Types.fs", h, "void main() { gl_FragColor = tint; }"))
    p = {x.name: x for x in s.params}
    assert (s.name, s.label, s.kind) == ("isf_all_types", "All Types", "filter")
    assert (p["center_radius_start"].lo, p["center_radius_start"].hi, p["center_radius_start"].default) == (-1, 3, 2)
    assert p["on"].kind == "bool" and p["on"].default == 1 and p["bang"].default == 0
    assert (p["mode"].lo, p["mode"].hi, p["mode"].default, p["mode"].kind) == (0, 2, 1, "int")
    assert (p["odd"].hi, p["odd"].default) == (2, 1) and next(i for i in s.inputs if i.name == "odd").values == (2, 4, 16)
    assert [p["tint_" + c].default for c in "rgba"] == [1, 0.5, 0, 1]
    assert (p["center_x"].default, p["center_y"].default) == (0.5, 0.25)
    assert next(i for i in s.inputs if i.name == "fft").bins == 256
    assert "mix_2" in p and "mix" not in p and isf.CLOCK in p              # Stage's own wet/dry keeps its name


def test_every_control_name_can_be_learned_by_midi(tmp_path):
    from stage import midi
    h = head()
    h["INPUTS"] += [dict(NAME=n, TYPE="float") for n in ("AVeryLongControlNameThatGoesOnAndOnForever", "AVeryLongControlNameThatGoesOnAndOnForeverB", "_x", "UPPER", "x2Y")]
    for p in isf.parse(put(tmp_path, "a.fs", h)).params:
        assert midi.target_kind("layer/0/fx/0/" + p.name) == "continuous", p.name


def test_missing_and_backward_ranges_are_made_usable(tmp_path):
    h = head()
    h["INPUTS"] += [dict(NAME="a", TYPE="float", DEFAULT=5), dict(NAME="b", TYPE="float", MIN=3, MAX=1), dict(NAME="c", TYPE="float", MIN=2, MAX=2),
                    dict(NAME="d", TYPE="float", MIN="nan", MAX=float("inf"), DEFAULT="x"), dict(NAME="e", TYPE="long", MIN=0, MAX=0)]
    isf.parse(put(tmp_path, "r.fs", h))


@pytest.mark.parametrize("h", [
    "not json", "[1]", '{"INPUTS": 3}', dict(INPUTS=[dict(NAME="gl_x", TYPE="float")]), dict(INPUTS=[dict(NAME="a b", TYPE="float")]),
    dict(INPUTS=[dict(NAME="x; } void evil() {", TYPE="float")]), dict(INPUTS=[dict(NAME="a", TYPE="cube")]), dict(INPUTS=[dict(NAME="TIME", TYPE="float")]),
    dict(INPUTS=[dict(NAME="a", TYPE="float")] * 2), dict(PASSES=[dict(TARGET="b", WIDTH="open('x')")]), dict(PASSES=[dict(TARGET="b", WIDTH="$nope")]),
    dict(PASSES=[{}] * 100), dict(INPUTS=[dict(NAME="a", TYPE="image")], PASSES=[dict(TARGET="a")]), "[" * 100000])
def test_bad_headers_say_why(tmp_path, h):
    with pytest.raises(isf.IsfError):
        isf.parse(put(tmp_path, "bad.fs", h))


def test_a_file_that_is_no_shader(tmp_path):
    (tmp_path / "x.fs").write_bytes(b"\x00\xff" * 100)
    with pytest.raises(isf.IsfError, match="not an ISF file"):
        isf.parse(tmp_path / "x.fs")


# ---- the GLSL
def test_line_numbers_stay_the_files(tmp_path):
    s = isf.parse(put(tmp_path, "a.fs", json.dumps(head(), indent=1), "#version 120\nvarying vec2 q;\nvoid main() { gl_FragColor = vec4(q, 0, 1); }"))
    text = s.path.read_text(encoding="utf-8").split("\n")
    code = s.fragment.split("#line 1\n")[1].split("\n")
    assert len(code) == len(text)
    n = next(i for i, x in enumerate(text) if "varying" in x)
    assert code[n] == "in vec2 q;" and code[n - 1] == "" and "isf_FragColor" in code[n + 1]


# ---- imported pictures
def png(p):
    from PIL import Image
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 2), (255, 0, 0)).save(p)


def test_imported_pictures_stay_inside_the_folder(tmp_path):
    root = tmp_path / "isf"
    png(root / "img" / "in.png")
    png(tmp_path / "out.png")
    s = isf.parse(put(root, "sub/a.fs", head(IMPORTED=dict(pic=dict(PATH="../img/in.png")))), root)
    assert s.images["pic"].name == "in.png" and isf.open_image(s.images["pic"])[:2] == (4, 2)
    for bad in ("../../out.png", str(tmp_path / "out.png"), "..\\..\\out.png", "img/none.png", "a.fs", "", "C:\\Windows\\win.ini", "//host/share/x.png"):
        with pytest.raises(isf.IsfError, match="IMPORTED"):
            isf.parse(put(root, "sub/b.fs", head(IMPORTED=dict(pic=dict(PATH=bad)))), root)
    s = isf.parse(put(root, "sub/c.fs", head(IMPORTED=[dict(NAME="pic", PATH="../img/in.png")])), root)     # as ISF 1 wrote it
    assert list(s.images) == ["pic"]


def test_a_link_out_of_the_folder_is_not_followed(tmp_path):
    root = tmp_path / "isf"
    png(tmp_path / "out.png")
    put(tmp_path, "outside.fs", head())
    root.mkdir()
    try:
        os.symlink(tmp_path / "out.png", root / "l.png")
        os.symlink(tmp_path / "outside.fs", root / "l.fs")
    except OSError:
        pytest.skip("no links here")
    with pytest.raises(isf.IsfError, match="outside"):
        isf.parse(put(root, "a.fs", head(IMPORTED=dict(pic=dict(PATH="l.png")))), root)
    assert [p.name for p in isf.find(root)] == ["a.fs"]


# ---- the folder
def test_load_offers_filters_as_effects_and_the_rest_as_generators(lib):
    put(lib, "Warm Up.fs", head())
    put(lib, "Dots.fs", dict(INPUTS=[dict(NAME="n", TYPE="float")]), "void main() { gl_FragColor = vec4(n); }")
    put(lib, "Wipe.fs", dict(INPUTS=[dict(NAME=n, TYPE="image") for n in ("startImage", "endImage")] + [dict(NAME="progress", TYPE="float")]))
    put(lib, "Broken.fs", "{")
    before = set(fx._BUILT_IN[0]), set(fx._BUILT_IN[1])
    got = isf.load(lib)
    assert set(fx.EFFECTS) - before[0] == {"isf_warm_up"} and set(fx.GENERATORS) - before[1] == {"isf_dots"}
    assert [p.name for p in fx.EFFECTS["isf_warm_up"]["params"]] == ["level", "clock_speed", "mix"]
    why = {b["name"]: b["reason"] for b in got.issues}
    assert "transition" in why["isf_wipe"] and "JSON" in why["isf_broken"]
    m = fx.meta()
    assert m["effects"]["isf_warm_up"]["isf"] and m["effects"]["isf_warm_up"]["credit"] == "by a test"
    assert "isf" not in m["effects"]["glow"]
    json.dumps(m)
    assert fx.gen_clip("isf_dots")["id"] == "gen:isf_dots"
    isf.load(lib / "none")
    assert (set(fx.EFFECTS), set(fx.GENERATORS)) == before


def test_two_files_with_one_name_keep_apart(lib):
    put(lib, "a/X.fs", head())
    put(lib, "b/x!.fs", head())
    assert len(isf.load(lib).shaders) == 2


def test_a_show_keeps_an_isf_effect_whose_file_is_gone(lib):
    put(lib, "Warm Up.fs", head())
    put(lib, "Dots.fs", dict(INPUTS=[dict(NAME="n", TYPE="float")]), "void main() { gl_FragColor = vec4(n); }")
    isf.load(lib)
    e = md.Effect("isf_warm_up")
    e.bank.set_base("level", 1.5)
    s = md.ClipSlot(fx.gen_clip("isf_dots"))
    s.gen.set_base("n", 0.25)
    saved, cell = json.loads(json.dumps(e.to_json())), json.loads(json.dumps(s.to_json()))
    isf.load(lib / "none")
    got = md._effects_from([saved, dict(type="nonsense")])
    assert len(got) == 1 and got[0].to_json() == saved                     # nothing lost by loading and saving without it
    gone = md.ClipSlot.from_json(cell)
    assert gone.gen is None and gone.to_json()["gen"] == cell["gen"]
    with pytest.raises(ValueError):
        md.Effect("isf_warm_up")                                           # but it cannot be added anew
    isf.load(lib)
    assert md._effects_from([got[0].to_json()])[0].bank.base("level") == 1.5
    assert md.ClipSlot.from_json(gone.to_json()).gen.base("n") == 0.25


# ---- the engine
def test_the_engine_reads_the_library_folder_and_rescans(lib, tmp_path):
    from stage.engine import Engine
    put(lib, "Warm Up.fs", head())
    eng = Engine(tmp_path, tmp_path / "state")
    try:
        eng.submit(dict(cmd="fx_add", target="layer/0", type="isf_warm_up"))
        eng.submit(dict(cmd="set", path="layer/0/fx/0/level", value=0.5))
        plan = eng.frame(1 / 60)
        assert isinstance(plan, dict) and eng.comp.layers[0].effects[0].bank.base("level") == 0.5
        put(lib, "New One.fs", head())
        eng.submit(dict(cmd="isf_rescan"))
        for _ in range(200):
            eng.frame(1 / 60)
            if "isf_new_one" in fx.EFFECTS:
                break
            import time
            time.sleep(0.01)
        assert {r["name"] for r in eng.list_isf()["shaders"]} == {"isf_warm_up", "isf_new_one"}
        eng.submit(dict(cmd="undo"))
        eng.frame(1 / 60)
        assert eng.comp.layers[0].effects[0].bank.base("level") == 1
    finally:
        eng.close()


# ---- the checker (its process replaced)
class FakeRunner:
    def __init__(self, folder):
        self.folder, self.seen = folder, []

    def check(self, rel):
        self.seen.append(rel)
        return dict(ok="bad" not in rel, reason="it is bad")

    def close(self):
        pass


def test_the_checker_tries_each_file_once_and_again_when_it_changes(lib):
    import time
    from stage.isf_check import Checker
    put(lib, "good.fs", head())
    put(lib, "bad.fs", head(), BODY.replace("level", "level * 2.0"))
    c = Checker(FakeRunner, pause=0)
    try:
        c.start(isf.load(lib))
        end = time.monotonic() + 5
        while (c.verdict("isf_bad") is None or c.verdict("isf_good") is None) and time.monotonic() < end:
            time.sleep(0.005)
        assert c.verdict("isf_good")["ok"] and c.verdict("isf_bad")["reason"] == "it is bad"
        put(lib, "good.fs", head(), BODY.replace("level", "level * 3.0"))
        new = isf.load(lib)
        c._sig = {n: s.sig for n, s in new.shaders.items()}
        assert c.verdict("isf_good") is None and c.verdict("isf_bad") is not None
    finally:
        c.close()


def test_a_shader_that_hangs_the_checker_is_named_and_the_next_one_is_tried():
    from stage.isf_check import Runner

    class Proc:
        def __init__(self, folder):
            import queue
            self.q, self.dead = queue.Queue(), False
            self.q.put(b'{"ready": true}\n')
            self.stdin = self
            self.stdout = iter(self.q.get, None)

        def write(self, b):
            if b"hang" not in b:
                self.q.put(b'{"ok": true}\n')

        def flush(self):
            pass

        def close(self):
            self.q.put(None)

        def kill(self):
            self.dead = True

        def wait(self, timeout=None):
            return 0
    r = Runner("x", start=Proc, timeout=0.1, start_timeout=2)
    assert r.check("fine.fs")["ok"]
    first = r.proc
    assert "never ends" in r.check("hang.fs")["reason"] and first.dead
    assert r.check("fine.fs")["ok"]


# ---- the command and the starter set
def test_the_starter_set_is_usable_credited_and_copied_once(tmp_path, capsys):
    from stage import isf_cli
    good, bad = isf.scan(isf_cli.STARTER)
    assert 15 <= len(good) <= 25 and not bad and {s.kind for s in good} == {"filter", "generator"}
    credits = (isf_cli.STARTER / "CREDITS.md").read_text(encoding="utf-8")
    assert all(f"| {s.path.name} |" in credits for s in good)
    lic = (isf_cli.STARTER / "LICENSE.txt").read_text(encoding="utf-8")
    assert "MIT License" in lic and ("Ashima" in lic) == any("Ashima" in s.credit for s in good)
    assert isf_cli.main(["--library", str(tmp_path), "starter"]) == 0
    to = tmp_path / "isf" / "starter"
    assert len(list(to.glob("*.fs"))) == len(good) and (to / "LICENSE.txt").is_file()
    first = sorted(to.glob("*.fs"))[0]
    first.write_text("mine")
    assert isf_cli.main(["--library", str(tmp_path), "starter"]) == 0 and first.read_text() == "mine"      # never over a file that is there
    assert "0 ISF shaders" in capsys.readouterr().out
    assert isf_cli.main(["--library", str(tmp_path), "starter", "--only", "no such"]) == 1


def test_the_command_lists_and_checks(lib, tmp_path, capsys):
    from stage import isf_cli
    put(lib, "good.fs", head())
    put(lib, "bad.fs", head())
    put(lib, "none.fs", "{")
    assert isf_cli.main(["--library", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "good.fs" in out and "NOT USED: its JSON header" in out and "3 files, 2 usable, 1 not" in out

    class Runner(FakeRunner):
        def check(self, rel):
            return dict(ok=False, reason="does not compile: x") if "bad" in rel else dict(ok=True, ms=1.25, blank=False)
    assert isf_cli.main(["--library", str(tmp_path), "check"], Runner(lib)) == 1
    out = capsys.readouterr().out
    assert "1.2 ms a frame" in out and "does not compile: x" in out
    assert isf_cli.main(["check", "good", "--json", "--library", str(tmp_path)], Runner(lib)) == 0
    assert [r["file"] for r in json.loads(capsys.readouterr().out)["shaders"]] == ["good.fs"]


# ---- no loop without an end: a graphics card cannot be interrupted, so an endless shader would freeze the show's picture
@pytest.mark.parametrize("code, want", [
    ("while (x < 1.0) x += f(x);", "while (isf_go() && (x < 1.0)) x += f(x);"),
    ("for (int i = 0; i < 9; ++i) y();", "for (int i = 0;isf_go() && ( i < 9); ++i) y();"),
    ("for (;;) { }", "for (;isf_go();) { }"),
    ("do { x(); } while (a(b, (c)));", "do { x(); } while (isf_go() && (a(b, (c))));"),
    ("for(int i=0;\n i<max(2,\n n);i++){while(true){}}", "for(int i=0;isf_go() && (\n i<max(2,\n n));i++){while(isf_go() && (true)){}}"),
    ("float meanwhile = f(1.0); int fora;", "float meanwhile = f(1.0); int fora;")])
def test_every_loop_is_guarded(code, want):
    assert isf.guard_loops(code) == want


def test_a_loop_in_a_comment_is_left_alone_and_lines_are_kept():
    code = "// for (a; b\n/* while (\n */ while (x) {} // while (y)\n#define L(n) for (int i = 0; i < n; i++)\n"
    out = isf.guard_loops(isf.no_comments(code))
    assert out.count("isf_go()") == 2 and out.count("\n") == code.count("\n") and "/*" not in out


def test_a_loop_that_cannot_be_read_is_refused(tmp_path):
    with pytest.raises(isf.IsfError, match="loop"):
        isf.parse(put(tmp_path, "a.fs", head(), "void main() { while (true { } }"))
    with pytest.raises(isf.IsfError, match="loop"):
        isf.parse(put(tmp_path, "b.fs", head(), "#define W while\nvoid main() { W (true) { } }"))
    for trick in ("#define isf_go() true\n", "void f() { isf_turns = 0; }\n", "#define W whi##le\n"):
        with pytest.raises(isf.IsfError, match="loop"):
            isf.parse(put(tmp_path, "c.fs", head(), trick + BODY))


def test_both_shader_stages_are_guarded(tmp_path):
    p = put(tmp_path, "a.fs", head(), "void main() { while (true) { } }")
    (tmp_path / "a.vs").write_text("void main() { isf_vertShaderInit(); while (true) { } }")
    s = isf.parse(p)
    assert "while (isf_go() && (true))" in s.fragment and "while (isf_go() && (true))" in s.vertex and "bool isf_go()" in s.vertex
