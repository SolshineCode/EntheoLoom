"""TDD tests for stage.bake.runner and stage.bake.queue (GPU-free, using fake renderers and fake ffmpeg)."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from loopkit import library as lk_lib  # noqa: E402
from stage.bake import library_entry, queue as bake_queue, recipe, runner  # noqa: E402


class _FakeProc:
    """Fake ffmpeg Popen that absorbs raw frames from stdin and writes a small dummy output file."""

    def __init__(self, cmd, stdin=None, stdout=None, stderr=None, **kw):
        self.cmd = list(cmd)
        self.out_path = Path(self.cmd[-1])
        self.stdin = io.BytesIO()
        self._closed = False
        self._written_bytes = 0

    def wait(self, timeout=None):
        self._written_bytes = self.stdin.tell() if not self.stdin.closed else self._written_bytes
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        # Write a deterministic compact payload proportional to frame count
        self.out_path.write_bytes(b"FAKEVID" + b"\x00" * 1024)
        return 0

    def kill(self):
        pass


def _fake_popen_factory(payload_bytes=2048):
    def popen(cmd, stdin=None, stdout=None, stderr=None, **kw):
        proc = _FakeProc(cmd, stdin=stdin, stdout=stdout, stderr=stderr, **kw)
        def wait(timeout=None):
            proc.out_path.parent.mkdir(parents=True, exist_ok=True)
            proc.out_path.write_bytes(b"V" * payload_bytes)
            return 0
        proc.wait = wait
        return proc
    return popen


def _fake_frame_renderer(rec, size, fps, frames):
    w, h = size
    ch = 4 if (rec.alpha and rec.codec != "h264_intra") else 3
    for i in range(frames):
        val = int((i * 255) // max(frames, 1))
        arr = np.full((h, w, ch), val, dtype=np.uint8)
        yield arr


def test_bake_one_writes_hap_clip_sidecar_and_credits_without_gpu(tmp_path):
    r = recipe.model_recipe(
        "temple",
        camera_move="orbit",
        beats=2,
        fps=10,
        bpm=120.0,
        size=(64, 36),
        licence="CC-BY-4.0",
        credits=[{"asset": "model:temple", "author": "Builder", "licence": "CC-BY-4.0"}],
    )
    res = runner.bake_one(
        r,
        tmp_path,
        frame_renderer=_fake_frame_renderer,
        ffmpeg="fake-ffmpeg",
        has_hap=True,
        popen=_fake_popen_factory(4096),
    )
    assert res.status == "written"
    assert res.codec == "hap"
    assert res.size == (64, 36)
    assert res.frames == 10
    assert res.video_bytes == 4096

    # Valid loopkit clip + credits sidecar
    scan = lk_lib.scan(tmp_path)
    assert scan.errors == [] and scan.warnings == []
    assert len(scan.clips) == 1
    clip_dir = tmp_path / "clips" / res.slug
    assert (clip_dir / f"{res.slug}.credits.json").is_file()
    assert library_entry.find_existing_by_key(tmp_path, r.recipe_key()) == res.slug


def test_bake_one_falls_back_to_h264_intra_when_hap_unavailable(tmp_path):
    r = recipe.model_recipe("orb", beats=2, fps=10, size=(66, 36))
    res = runner.bake_one(
        r,
        tmp_path,
        frame_renderer=_fake_frame_renderer,
        ffmpeg="fake-ffmpeg",
        has_hap=False,
        popen=_fake_popen_factory(2048),
    )
    assert res.codec == "h264_intra"
    assert res.size == (66, 36)  # even width kept for h264_intra
    assert (tmp_path / "clips" / res.slug / f"{res.slug}.mp4").is_file()


def test_bake_one_uses_stage_compositor_interface_when_compositor_is_injected(tmp_path):
    """Verify the real compositor path drives Stage's Compositor.render(plan, target, dt) — no second renderer."""
    rendered_plans = []

    class _FakeFbo:
        def __init__(self, w, h):
            self.size = (w, h)
            self.viewport = (0, 0, w, h)

        def read(self, components=4):
            return bytes(self.size[0] * self.size[1] * components)

    class _FakeCompositor:
        def __init__(self):
            self.flash_limit = True

        def render(self, plan, target=None, dt=None):
            rendered_plans.append((plan, target.size, dt))

    r = recipe.fly_recipe("city_street", axis=0, beats=1, fps=6, bpm=120.0, size=(64, 36))
    comp = _FakeCompositor()
    fbo = _FakeFbo(64, 36)

    frames_gen = runner.render_via_compositor(r, comp, fbo)
    frames = list(frames_gen)
    assert len(frames) == 3
    assert len(rendered_plans) == 3
    assert comp.flash_limit is True  # output safety limit untouched
    assert rendered_plans[0][0]["layers"][0]["draws"][0]["gen"]["fly"] == 1.0
    assert frames[0].shape == (36, 64, 3)


def test_bake_one_cleans_up_reserved_dir_on_renderer_failure(tmp_path):
    r = recipe.model_recipe("broken", beats=1, fps=6, size=(64, 36))

    def boom(rec, size, fps, frames):
        yield np.zeros((size[1], size[0], 3), dtype=np.uint8)
        raise RuntimeError("simulated render crash")

    with pytest.raises(RuntimeError, match="simulated render crash"):
        runner.bake_one(r, tmp_path, frame_renderer=boom, ffmpeg="fake-ffmpeg", has_hap=True, popen=_fake_popen_factory())

    clips_dir = tmp_path / "clips"
    assert not clips_dir.exists() or list(clips_dir.iterdir()) == []


def test_queue_saves_progress_per_item_and_skips_finished_on_restart(tmp_path):
    recipes = recipe.expand_model_variants("temple", camera_moves=("orbit", "hero_tilt", "low_sweep"), beats=1, fps=6, size=(64, 36))
    q_file = tmp_path / ".stage" / "bake_queue.json"
    calls = []

    def bake_stop_after_two(rec, lib_root):
        calls.append(rec.params["camera_move"])
        if len(calls) == 2:
            # Simulate a crash during item 2 after item 1 already finished and saved
            raise RuntimeError("power cut")
        return runner.bake_one(
            rec, lib_root, frame_renderer=_fake_frame_renderer, ffmpeg="fake-ffmpeg", has_hap=True, popen=_fake_popen_factory(1024)
        )

    q1 = bake_queue.BakeQueue(tmp_path, queue_path=q_file, budget_bytes=10 * 1024 * 1024)
    q1.add(recipes)
    snapshots = []
    with pytest.raises(RuntimeError, match="power cut"):
        q1.run(bake_fn=bake_stop_after_two, on_progress=lambda s: snapshots.append(dict(s)), stop_on_error=True)

    assert calls == ["orbit", "hero_tilt"]
    assert q_file.is_file()
    assert any(s["done"] == 1 for s in snapshots)

    # Restart with a fresh BakeQueue loading the same queue file: item 1 is skipped, items 2 & 3 finish!
    calls2 = []

    def bake_ok(rec, lib_root):
        calls2.append(rec.params["camera_move"])
        return runner.bake_one(
            rec, lib_root, frame_renderer=_fake_frame_renderer, ffmpeg="fake-ffmpeg", has_hap=True, popen=_fake_popen_factory(1024)
        )

    q2 = bake_queue.BakeQueue(tmp_path, queue_path=q_file, budget_bytes=10 * 1024 * 1024)
    # Re-adding the same recipes is idempotent
    q2.add(recipes)
    summary = q2.run(bake_fn=bake_ok)
    assert calls2 == ["hero_tilt", "low_sweep"]
    assert summary["done"] + summary["skipped"] == 3
    assert summary["failed"] == 0

    # A brand new queue file against the same library ALSO skips all 3 via sidecar recipe_key lookup
    calls3 = []
    q3 = bake_queue.BakeQueue(tmp_path, queue_path=tmp_path / "fresh_queue.json", budget_bytes=10 * 1024 * 1024)
    q3.add(recipes)
    summary3 = q3.run(bake_fn=lambda rec, lib_root: calls3.append(rec))
    assert calls3 == []
    assert summary3["skipped"] == 3


def test_queue_refuses_clearly_when_over_library_size_budget(tmp_path):
    r1 = recipe.model_recipe("heavy", beats=8, fps=30, size=(854, 480))
    # Tiny 50 KB budget — far below the estimated size of an 8-beat 854x480 HAP clip
    q = bake_queue.BakeQueue(tmp_path, budget_bytes=50 * 1024)
    q.add([r1])

    called = []
    with pytest.raises(bake_queue.BudgetExceededError, match="budget"):
        q.run(bake_fn=lambda rec, lib_root: called.append(rec))

    assert called == []  # refused BEFORE rendering started
    prog = q.progress()
    assert prog["refused_budget"] == 1
    assert prog["done"] == 0


def test_queue_never_deletes_outside_clips_dir_on_bad_slug(tmp_path):
    victim = tmp_path / "important_keep"
    victim.mkdir()
    (victim / "data.txt").write_text("do not delete", encoding="utf-8")
    lib_root = tmp_path / "lib"
    (lib_root / "clips").mkdir(parents=True)
    # Pre-fill library close to budget so post-bake rollback triggers
    (lib_root / "clips" / "existing.bin").write_bytes(b"x" * 200_000)

    r1 = recipe.model_recipe("temple", beats=1, fps=6, size=(64, 36))
    q = bake_queue.BakeQueue(lib_root, budget_bytes=250_000)
    q.add([r1])

    def evil_worker(rec, root):
        (lib_root / "clips" / "big.bin").write_bytes(b"y" * 100_000)
        return runner.BakeResult(slug="../../important_keep", status="written", codec="hap",
                                 size=(64, 36), frames=3, video_bytes=100_000, seam=None, seconds=0.01)

    with pytest.raises(bake_queue.BudgetExceededError):
        q.run(bake_fn=evil_worker)
    assert (victim / "data.txt").is_file()


def test_queue_rebakes_done_and_skipped_items_when_video_is_missing(tmp_path):
    r1 = recipe.model_recipe("temple", camera_move="orbit", beats=1, fps=6, size=(64, 36))
    r2 = recipe.model_recipe("temple", camera_move="hero_tilt", beats=1, fps=6, size=(64, 36))
    q_file = tmp_path / ".stage" / "bake_queue.json"

    calls = []
    def bake_ok(rec, lib_root):
        calls.append(rec.params["camera_move"])
        return runner.bake_one(
            rec, lib_root, frame_renderer=_fake_frame_renderer, ffmpeg="fake-ffmpeg", has_hap=True, popen=_fake_popen_factory(1024)
        )

    q1 = bake_queue.BakeQueue(tmp_path, queue_path=q_file, budget_bytes=10 * 1024 * 1024)
    q1.add([r1, r2])
    q1.run(bake_fn=bake_ok)
    assert calls == ["orbit", "hero_tilt"]

    # Mark second item as "skipped" in persisted queue to exercise both done and skipped branches
    doc = json.loads(q_file.read_text(encoding="utf-8"))
    doc["items"][1]["status"] = "skipped"
    q_file.write_text(json.dumps(doc), encoding="utf-8")

    # Delete ONLY the .mov videos while leaving .loop.json sidecars behind
    for it in doc["items"]:
        slug = it["slug"]
        vid = tmp_path / "clips" / slug / f"{slug}.mov"
        assert vid.is_file()
        vid.unlink()

    calls2 = []
    def bake_again(rec, lib_root):
        calls2.append(rec.params["camera_move"])
        return runner.bake_one(
            rec, lib_root, frame_renderer=_fake_frame_renderer, ffmpeg="fake-ffmpeg", has_hap=True, popen=_fake_popen_factory(1024)
        )

    q2 = bake_queue.BakeQueue(tmp_path, queue_path=q_file, budget_bytes=10 * 1024 * 1024)
    summary = q2.run(bake_fn=bake_again)
    assert calls2 == ["orbit", "hero_tilt"]
    assert summary["done"] == 2 and summary["failed"] == 0


def test_queue_validates_worker_and_persisted_slugs_before_rollback_or_persistence(tmp_path):
    # 1) Post-bake over-budget rollback with unsafe worker slug must NOT delete outside clips/
    victim = tmp_path / "important_keep"
    victim.mkdir()
    (victim / "data.txt").write_text("do not delete", encoding="utf-8")
    lib_root = tmp_path / "lib"
    (lib_root / "clips").mkdir(parents=True)

    r1 = recipe.model_recipe("temple", beats=1, fps=6, size=(64, 36))
    # Budget large enough to pass pre-bake estimate, small enough that worker's file exceeds it
    q = bake_queue.BakeQueue(lib_root, budget_bytes=200_000)
    q.add([r1])

    worker_ran = [False]
    def evil_over_budget(rec, root):
        worker_ran[0] = True
        (lib_root / "clips" / "big.bin").write_bytes(b"y" * 250_000)
        return runner.BakeResult(slug="../../important_keep", status="written", codec="hap",
                                 size=(64, 36), frames=3, video_bytes=250_000, seam=None, seconds=0.01)

    summary = q.run(bake_fn=evil_over_budget)
    assert worker_ran[0] is True
    assert (victim / "data.txt").is_file()
    assert summary["failed"] == 1 and summary["done"] == 0
    assert q.items()[0]["slug"] is None

    # 2) Under-budget unsafe worker slug must also be rejected and never persisted
    lib2 = tmp_path / "lib2"
    (lib2 / "clips").mkdir(parents=True)
    q2 = bake_queue.BakeQueue(lib2, budget_bytes=10 * 1024 * 1024)
    q2.add([r1])
    s2 = q2.run(bake_fn=lambda rec, root: runner.BakeResult(
        slug="../../important_keep", status="written", codec="hap",
        size=(64, 36), frames=3, video_bytes=100, seam=None, seconds=0.01,
    ))
    assert s2["failed"] == 1 and q2.items()[0]["slug"] is None

    # 3) Persisted traversal slug on restart must be sanitized/rejected (not treated as valid)
    lib3 = tmp_path / "lib3"
    (lib3 / "clips").mkdir(parents=True)
    q3_file = lib3 / ".stage" / "bake_queue.json"
    q3_file.parent.mkdir(parents=True)
    q3_file.write_text(json.dumps({
        "format": bake_queue.QUEUE_FORMAT,
        "version": bake_queue.QUEUE_VERSION,
        "items": [{
            "recipe_key": r1.recipe_key(),
            "title": r1.title,
            "kind": r1.kind,
            "recipe": r1.to_dict(),
            "status": "done",
            "slug": "../../important_keep",
            "error": None,
            "video_bytes": 0,
            "seconds": 0.0,
        }],
    }), encoding="utf-8")
    q3 = bake_queue.BakeQueue(lib3, queue_path=q3_file, budget_bytes=10 * 1024 * 1024)
    assert q3.items()[0]["slug"] is None
    assert q3.items()[0]["status"] == "pending"


# ---- the output flash limiter is opt-in for a bake: never forced on --------------------------------------------

def test_the_bake_compositor_has_the_flash_limiter_off_by_default_and_on_only_when_asked(tmp_path):
    assert runner.StageCompositorRenderer(tmp_path).compositor_kwargs()["flash_limit"] is False
    assert runner.StageCompositorRenderer(tmp_path, flash_limit=True).compositor_kwargs()["flash_limit"] is True
    assert runner.StageCompositorRenderer(tmp_path, flash_limit=True).compositor_kwargs()["preview_rate"] is None


def _recording_renderer(seen):
    class _R:
        def __init__(self, root, **kw):
            seen.append(kw)

        def __call__(self, rec, size, fps, frames):
            return _fake_frame_renderer(rec, size, fps, frames)
    return _R


def test_bake_one_builds_its_default_renderer_unlimited_unless_flash_limit_is_passed(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(runner, "StageCompositorRenderer", _recording_renderer(seen))
    kw = dict(ffmpeg="fake-ffmpeg", has_hap=True, popen=_fake_popen_factory())
    runner.bake_one(recipe.model_recipe("temple", camera_move="orbit", beats=2, fps=10, bpm=120.0, size=(64, 36)), tmp_path / "a", **kw)
    runner.bake_one(recipe.model_recipe("temple", camera_move="orbit", beats=2, fps=10, bpm=120.0, size=(64, 36)), tmp_path / "b", flash_limit=True, **kw)
    assert [bool(k.get("flash_limit", False)) for k in seen] == [False, True]
