"""stage.visionjobs: analysing already-imported clips asynchronously (status polling), the consent gate, and the
`vision` control command and HTTP routes that use it."""
import json
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import sidecar as sc  # noqa: E402
from loopkit import vision as vz  # noqa: E402
from stage import visionjobs as vj  # noqa: E402


def make_clip(root, slug="c1", frames=120):
    d = Path(root) / "clips" / slug
    d.mkdir(parents=True)
    sc.save(d / f"{slug}.loop.json", sc.new_sidecar(video=f"{slug}.mov", width=160, height=96, fps=24, frames=frames, beats=4, codec="hap"))
    return d / f"{slug}.loop.json"


def block(backend):
    return vz.vision_block(dict(backend=backend, model="m", title=backend, description="", tags=[],
                                events=[dict(t=1.0, frame=24, label="hit", kind="impact", strength=0.9, refined=True)]), 120.0, 24.0)


def wait(fn, s=5.0):
    end = time.monotonic() + s
    while time.monotonic() < end:
        v = fn()
        if v:
            return v
        time.sleep(0.01)
    raise AssertionError("timed out")


class Gate:
    """An annotate function that waits to be released, so a job can be seen running."""
    def __init__(self):
        self.go, self.calls = threading.Event(), []

    def __call__(self, sp, backend, progress=None, **k):
        self.calls.append(backend)
        progress and progress("asking " + backend)
        self.go.wait(5)
        blk = block("agy" if backend != "local" else "local")
        d = sc.load(sp)
        d["vision"] = blk
        sc.save(sp, d)
        return blk


def test_job_runs_in_the_background_with_status(tmp_path):
    make_clip(tmp_path)
    g = Gate()
    jobs = vj.VisionJobs(tmp_path, annotate=g)
    jid = jobs.submit("c1", "local")
    st = wait(lambda: next((j for j in jobs.jobs() if j["id"] == jid and j["state"] == "running"), None))
    assert st["step"] == "asking local" and st["backend"] == "local" and st["clip"] == "c1"
    g.go.set()
    done = wait(lambda: next((j for j in jobs.jobs() if j["id"] == jid and j["state"] == "done"), None))
    assert done["events"] == 1 and done["status"] == "ok" and done["seconds"] >= 0
    jobs.close()


def test_agy_and_both_need_confirm_external_and_local_does_not(tmp_path):
    make_clip(tmp_path)
    g = Gate()
    g.go.set()
    jobs = vj.VisionJobs(tmp_path, annotate=g)
    for b in ("agy", "both"):
        with pytest.raises(vz.ConsentError):
            jobs.submit("c1", b)
        with pytest.raises(vz.ConsentError):
            jobs.submit("c1", b, confirm_external="yes")                  # only a real true counts
    assert g.calls == []
    assert jobs.submit("c1", "agy", confirm_external=True) and jobs.submit("c1", "local")
    jobs.close()


def test_bad_input_is_refused(tmp_path):
    make_clip(tmp_path)
    jobs = vj.VisionJobs(tmp_path, annotate=Gate())
    for kw in (dict(clip="nope", backend="local"), dict(clip="../x", backend="local"), dict(clip="c1", backend="off"), dict(clip="c1", backend="cloud")):
        with pytest.raises(ValueError):
            jobs.submit(**kw)
    jobs.close()


def test_a_crashing_annotate_is_a_failed_job_not_a_dead_worker(tmp_path):
    make_clip(tmp_path)
    calls = []

    def boom(sp, backend, **k):
        calls.append(1)
        raise RuntimeError("kaput")
    jobs = vj.VisionJobs(tmp_path, annotate=boom)
    a = jobs.submit("c1", "local")
    wait(lambda: next((j for j in jobs.jobs() if j["id"] == a and j["state"] == "failed"), None))
    assert "kaput" in next(j for j in jobs.jobs() if j["id"] == a)["note"]
    b = jobs.submit("c1", "local")
    wait(lambda: next((j for j in jobs.jobs() if j["id"] == b and j["state"] == "failed"), None))
    assert len(calls) == 2
    jobs.close()


def test_show_and_clear(tmp_path):
    sp = make_clip(tmp_path)
    jobs = vj.VisionJobs(tmp_path, annotate=Gate())
    assert jobs.show("c1") is None
    d = sc.load(sp)
    d["vision"] = block("local")
    sc.save(sp, d)
    s = jobs.show("c1")
    assert s["backend"] == "local" and s["events"] and s["anchor"]["label"] == "hit"
    assert jobs.clear("c1") is True and jobs.show("c1") is None
    jobs.close()


def test_waiting_jobs_are_capped(tmp_path):
    make_clip(tmp_path)
    g = Gate()
    jobs = vj.VisionJobs(tmp_path, annotate=g, max_waiting=2)
    jobs.submit("c1", "local")
    wait(lambda: g.calls)
    jobs.submit("c1", "local")
    with pytest.raises(vj.QueueFull):
        jobs.submit("c1", "local")
    g.go.set()
    jobs.close()


# ---------------------------------------------------------------- the control command

from test_stage_engine import env, run, send  # noqa: E402,F401


def test_ctl_vision_ops(env):
    sp = make_clip(env.library_root, "ctl-clip")
    g = Gate()
    env.vision = vj.VisionJobs(env.library_root, annotate=g)
    send(env, dict(cmd="vision", op="analyse", clip="ctl-clip", backend="local"))
    wait(lambda: g.calls)
    run(env)
    live = env.live()["vision"]
    assert live["jobs"] and live["jobs"][0]["state"] in ("running", "queued")
    g.go.set()
    wait(lambda: env.vision.jobs()[0]["state"] == "done")
    send(env, dict(cmd="vision", op="show", clip="ctl-clip"))
    run(env)
    assert env.live()["vision"]["shown"]["clip"] == "ctl-clip" and env.live()["vision"]["shown"]["backend"] == "local"
    send(env, dict(cmd="vision", op="clear", clip="ctl-clip"))
    run(env)
    assert "vision" not in sc.load(sp)
    env.vision.close()


def test_ctl_vision_refuses_agy_without_confirm_external(env):
    make_clip(env.library_root, "ctl-clip")
    g = Gate()
    g.go.set()
    env.vision = vj.VisionJobs(env.library_root, annotate=g)
    n = len(env.live()["errors"])
    send(env, dict(cmd="vision", op="analyse", clip="ctl-clip", backend="agy"))
    send(env, dict(cmd="vision", op="analyse", clip="ctl-clip", backend="both", confirm_external=False))
    run(env)
    errs = env.live()["errors"]
    assert len(errs) == n + 2 and "confirm_external" in errs[-1]["error"] and g.calls == []
    send(env, dict(cmd="vision", op="analyse", clip="ctl-clip", backend="agy", confirm_external=True))
    wait(lambda: g.calls == ["agy"])
    env.vision.close()


def test_ctl_vision_bad_op_or_backend(env):
    make_clip(env.library_root, "ctl-clip")
    env.vision = vj.VisionJobs(env.library_root, annotate=Gate())
    n = len(env.live()["errors"])
    send(env, dict(cmd="vision", op="explode", clip="ctl-clip"))
    send(env, dict(cmd="vision", op="analyse", clip="ctl-clip", backend="off"))
    run(env)
    assert len(env.live()["errors"]) == n + 2
    env.vision.close()


# ---------------------------------------------------------------- the HTTP routes

from test_stage_importer import call, web  # noqa: E402,F401


def with_jobs(web, g):
    make_clip(web.lib.root, "h1")
    jobs = vj.VisionJobs(web.lib.root, annotate=g)
    web.engine._vision_jobs = lambda: jobs
    return jobs


def test_http_analyse_poll_show_clear(web):
    g = Gate()
    jobs = with_jobs(web, g)
    s, out = call(web, "POST", "/api/library/vision/analyse", json.dumps(dict(clip="h1", backend="local")).encode())
    assert s == 200 and out["ok"] and isinstance(out["job"], int)
    wait(lambda: g.calls)
    s, out = call(web, "GET", "/api/library/vision")
    assert s == 200 and out["jobs"][0]["state"] == "running" and out["jobs"][0]["step"] == "asking local"
    g.go.set()
    wait(lambda: call(web, "GET", "/api/library/vision")[1]["jobs"][0]["state"] == "done")
    s, out = call(web, "GET", "/api/library/vision?clip=h1")
    assert out["shown"]["backend"] == "local" and out["shown"]["events"]
    assert call(web, "GET", "/api/library/vision?clip=nope")[0] == 404
    assert call(web, "POST", "/api/library/vision/clear", json.dumps(dict(clip="h1")).encode())[1]["cleared"] is True
    assert call(web, "GET", "/api/library/vision?clip=h1")[1]["shown"] is None
    jobs.close()


def test_http_agy_needs_confirm_external_and_a_token(web):
    g = Gate()
    g.go.set()
    jobs = with_jobs(web, g)
    for b in ("agy", "both"):
        s, out = call(web, "POST", "/api/library/vision/analyse", json.dumps(dict(clip="h1", backend=b)).encode())
        assert s == 403 and "external" in out["error"].lower()
    assert call(web, "POST", "/api/library/vision/analyse", json.dumps(dict(clip="h1", backend="agy", confirm_external="true")).encode())[0] == 403
    assert g.calls == []
    assert call(web, "POST", "/api/library/vision/analyse", json.dumps(dict(clip="h1", backend="both", confirm_external=True)).encode())[0] == 200
    assert call(web, "POST", "/api/library/vision/analyse", json.dumps(dict(clip="h1", backend="local")).encode(), token=False)[0] == 403
    assert call(web, "POST", "/api/library/vision/analyse", b"nope")[0] == 400
    assert call(web, "POST", "/api/library/vision/analyse", json.dumps(dict(clip="zz", backend="local")).encode())[0] == 400
    jobs.close()
