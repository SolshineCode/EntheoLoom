"""Restart-safe bake queue with progress snapshots and a library size budget.

State is persisted atomically after every item transition (default `<library>/.stage/bake_queue.json`). On restart,
any item left in `"running"` resets to `"pending"`, and any item whose `recipe_key` already has a finished clip in the
library is skipped. Before rendering each item (and again after writing), the queue checks the library's disk usage
against `budget_bytes` (default 4 GB) and refuses clearly when over budget.
"""
import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

from loopkit import library as _lk_lib
from loopkit import sidecar as _lk_sc
from stage.lean import budgets as _lean_budgets
from stage.lean.profile import LeanProfile

from . import library_entry as _entry
from . import recipe as _rec
from . import runner as _runner

QUEUE_FORMAT = "stage-bake-queue"
QUEUE_VERSION = 1
DEFAULT_LIBRARY_BUDGET_BYTES = 4 * 1024 ** 3  # 4 GB default library budget

# Conservative bytes-per-pixel-per-frame estimates used for pre-bake budget checks
_CODEC_BPPF = {
    "hap": 0.45,          # DXT1 (0.5 B/px) with Snappy compression
    "hap_q": 0.85,        # DXT5 YCoCg (1.0 B/px) with Snappy compression
    "hap_alpha": 0.85,    # DXT5 RGBA (1.0 B/px) with Snappy compression
    "h264_intra": 0.18,   # all-intra CRF 16 H.264
}


class BudgetExceededError(RuntimeError):
    """Raised when baking another item would exceed the library's configured size budget."""


def measure_library_bytes(library_root) -> int:
    """Total bytes on disk used by `clips/` and `models/` inside `library_root`."""
    root = Path(library_root)
    total = 0
    for sub in (_lk_lib.CLIPS_DIR, "models"):
        d = root / sub
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
    return total


def estimate_clip_bytes(rec: _rec.BakeRecipe, *, has_hap: bool = True) -> int:
    """Estimate output size in bytes (video + sidecars) before rendering so over-budget bakes are refused early."""
    codec = _rec.choose_codec(rec.codec, has_hap=has_hap, alpha=rec.alpha)
    w, h = _rec.align_size(rec.size, codec)
    frames = rec.frames()
    bppf = _CODEC_BPPF.get(codec, 0.5)
    # Add 64 KB for thumbnail, sidecar, credits sidecar and container headers
    return int(round(w * h * frames * bppf)) + 64 * 1024


def _fmt_mb(nbytes: int) -> str:
    return f"{nbytes / (1024 ** 2):.1f} MB"


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


class BakeQueue:
    """Restart-safe persistent bake queue enforcing a library size budget."""

    def __init__(
        self,
        library_root,
        *,
        queue_path=None,
        budget_bytes: int = DEFAULT_LIBRARY_BUDGET_BYTES,
        has_hap: bool = True,
        profile: Optional[LeanProfile] = None,
    ):
        if isinstance(budget_bytes, bool) or not isinstance(budget_bytes, int) or budget_bytes <= 0:
            raise ValueError(f"budget_bytes must be a positive whole number, got {budget_bytes!r}")
        self.library_root = Path(library_root)
        self.queue_path = Path(queue_path) if queue_path is not None else (self.library_root / ".stage" / "bake_queue.json")
        self.budget_bytes = int(budget_bytes)
        self.has_hap = bool(has_hap)
        self.profile = profile
        self._lock = threading.Lock()
        self._items: List[dict] = []
        self._load()

    def _safe_clip_dir(self, slug) -> Optional[Path]:
        """Return the resolved clip directory under `clips/` when `slug` is a valid safe slug, else None."""
        if not isinstance(slug, str) or not slug:
            return None
        try:
            _lk_lib.check_slug(slug)
            clips_root = (self.library_root / _lk_lib.CLIPS_DIR).resolve()
            clip_dir = (clips_root / slug).resolve()
            if clip_dir == clips_root or not clip_dir.is_relative_to(clips_root):
                return None
            return clip_dir
        except (OSError, RuntimeError, ValueError):
            return None

    def _load(self) -> None:
        if not self.queue_path.is_file():
            return
        try:
            raw = json.loads(self.queue_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict) or raw.get("format") != QUEUE_FORMAT:
            return
        items = raw.get("items")
        if not isinstance(items, list):
            return
        cleaned: List[dict] = []
        for it in items:
            if not isinstance(it, dict) or not isinstance(it.get("recipe"), dict):
                continue
            try:
                rec = _rec.BakeRecipe.from_dict(it["recipe"])
            except ValueError:
                continue
            status = it.get("status", "pending")
            if status == "running":
                status = "pending"  # interrupted mid-bake: safe to retry
            raw_slug = it.get("slug")
            slug = raw_slug if (raw_slug is None or self._safe_clip_dir(raw_slug) is not None) else None
            if raw_slug is not None and slug is None and status in ("done", "skipped"):
                status = "pending"
            cleaned.append({
                "recipe_key": rec.recipe_key(),
                "title": rec.title,
                "kind": rec.kind,
                "recipe": rec.to_dict(),
                "status": status,
                "slug": slug,
                "video_bytes": int(it.get("video_bytes") or 0),
                "error": it.get("error"),
                "seconds": float(it.get("seconds") or 0.0),
            })
        self._items = cleaned

    def _save(self) -> None:
        doc = {
            "format": QUEUE_FORMAT,
            "version": QUEUE_VERSION,
            "budget_bytes": self.budget_bytes,
            "items": self._items,
        }
        _write_json_atomic(self.queue_path, doc)

    def add(self, recipes: Iterable[_rec.BakeRecipe], *, force: bool = False) -> int:
        """Append recipes to the queue, skipping duplicates by `recipe_key` unless `force=True`."""
        added = 0
        with self._lock:
            existing = {it["recipe_key"]: it for it in self._items}
            for rec in recipes:
                if not isinstance(rec, _rec.BakeRecipe):
                    raise ValueError("queue items must be BakeRecipe instances")
                key = rec.recipe_key()
                prev = existing.get(key)
                if prev is not None:
                    if force or prev["status"] in ("failed", "refused_budget"):
                        prev["status"] = "pending"
                        prev["error"] = None
                    continue
                item = {
                    "recipe_key": key,
                    "title": rec.title,
                    "kind": rec.kind,
                    "recipe": rec.to_dict(),
                    "status": "pending",
                    "slug": None,
                    "video_bytes": 0,
                    "error": None,
                    "seconds": 0.0,
                }
                self._items.append(item)
                existing[key] = item
                added += 1
            self._save()
        return added

    def items(self) -> List[dict]:
        with self._lock:
            return [dict(it) for it in self._items]

    def progress(self) -> dict:
        with self._lock:
            counts = {s: 0 for s in ("pending", "running", "done", "skipped", "failed", "refused_budget")}
            current = None
            for it in self._items:
                st = it["status"]
                if st in counts:
                    counts[st] += 1
                if st == "running":
                    current = it["title"]
            total = len(self._items)
            finished = counts["done"] + counts["skipped"] + counts["failed"] + counts["refused_budget"]
        lib_bytes = measure_library_bytes(self.library_root)
        return {
            "total": total,
            **counts,
            "current": current,
            "pct": round(100.0 * finished / total, 1) if total else 100.0,
            "library_bytes": lib_bytes,
            "budget_bytes": self.budget_bytes,
            "remaining_bytes": max(0, self.budget_bytes - lib_bytes),
        }

    def _clip_output_valid(self, slug: Optional[str]) -> bool:
        """True when `slug` has a readable sidecar and an existing video file inside its clip directory."""
        clip_dir = self._safe_clip_dir(slug)
        if clip_dir is None:
            return False
        sc_path = clip_dir / f"{slug}.loop.json"
        if not sc_path.is_file():
            return False
        try:
            data = _lk_sc.load(sc_path)
        except Exception:
            return False
        video = data.get("video")
        if not isinstance(video, str) or not video or "/" in video or "\\" in video or "\x00" in video:
            return False
        vpath = clip_dir / video
        try:
            return vpath.is_file() and vpath.resolve().is_relative_to(clip_dir.resolve())
        except (OSError, ValueError):
            return False

    def run(
        self,
        *,
        bake_fn: Optional[Callable] = None,
        on_progress: Optional[Callable[[dict], None]] = None,
        stop_on_error: bool = False,
        raise_on_budget: bool = True,
        retry_failed: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> dict:
        """Execute all pending items in order, saving per-item progress atomically as each finishes."""
        worker = bake_fn if bake_fn is not None else _runner.bake_one

        def _emit():
            if on_progress is not None:
                on_progress(self.progress())

        with self._lock:
            if retry_failed:
                for it in self._items:
                    if it["status"] == "failed":
                        it["status"] = "pending"
                        it["error"] = None
            self._save()

        _emit()

        for idx in range(len(self._items)):
            if cancel_event is not None and cancel_event.is_set():
                break
            with self._lock:
                it = self._items[idx]
                status = it["status"]
                rec = _rec.BakeRecipe.from_dict(it["recipe"])
                key = it["recipe_key"]

            if status in ("done", "skipped"):
                # Verify the output sidecar and referenced video still exist on disk; if removed, re-bake
                if self._clip_output_valid(it.get("slug")):
                    continue
                with self._lock:
                    it["status"] = "pending"
                    it["slug"] = None
                    self._save()
            elif status not in ("pending",):
                continue

            # Restart-safe skip: check whether the library already holds a finished clip for this recipe_key
            hit = _entry.find_existing_by_key(self.library_root, key)
            if hit is not None:
                with self._lock:
                    it["status"] = "skipped"
                    it["slug"] = hit
                    it["error"] = None
                    self._save()
                _emit()
                continue

            # Pre-bake Lean profile VRAM budget check (when a LeanProfile is attached)
            if self.profile is not None and self.profile.active:
                codec = _rec.choose_codec(rec.codec, has_hap=self.has_hap, alpha=rec.alpha)
                aw, ah = _rec.align_size(rec.size, codec)
                est_vram = _lean_budgets.estimate_clip_vram_mb(aw, ah, rec.frames(), codec)
                vram_lim = _lean_budgets.max_clip_vram_mb(self.profile)
                if est_vram > vram_lim:
                    msg = (
                        f"Lean profile {self.profile.name!r} clip VRAM budget exceeded for {rec.title!r}: "
                        f"estimated {est_vram:.1f} MB ({aw}x{ah}, {rec.frames()} frames, {codec}) "
                        f"exceeds {vram_lim:.1f} MB single-clip cap (cache budget {self.profile.vram_budget_mb} MB)"
                    )
                    with self._lock:
                        it["status"] = "refused_budget"
                        it["error"] = msg
                        self._save()
                    _emit()
                    if raise_on_budget:
                        raise BudgetExceededError(msg)
                    break

            # Pre-bake size budget check
            used = measure_library_bytes(self.library_root)
            est = estimate_clip_bytes(rec, has_hap=self.has_hap)
            if used >= self.budget_bytes or used + est > self.budget_bytes:
                msg = (
                    f"library size budget exceeded for {rec.title!r}: "
                    f"library uses {_fmt_mb(used)}, estimated clip adds {_fmt_mb(est)}, "
                    f"budget is {_fmt_mb(self.budget_bytes)}"
                )
                with self._lock:
                    it["status"] = "refused_budget"
                    it["error"] = msg
                    self._save()
                _emit()
                if raise_on_budget:
                    raise BudgetExceededError(msg)
                break

            with self._lock:
                it["status"] = "running"
                it["error"] = None
                self._save()
            _emit()

            t0 = time.monotonic()
            try:
                res = worker(rec, self.library_root)
            except Exception as ex:
                with self._lock:
                    it["status"] = "failed"
                    it["error"] = f"{type(ex).__name__}: {ex}"
                    it["seconds"] = round(time.monotonic() - t0, 3)
                    self._save()
                _emit()
                if stop_on_error:
                    raise
                continue

            res_slug = getattr(res, "slug", None)
            safe_dir = self._safe_clip_dir(res_slug) if res_slug is not None else None
            if res_slug is not None and safe_dir is None:
                msg = f"unsafe clip slug from worker: {res_slug!r}"
                with self._lock:
                    it["status"] = "failed"
                    it["slug"] = None
                    it["error"] = msg
                    it["seconds"] = round(time.monotonic() - t0, 3)
                    self._save()
                _emit()
                if stop_on_error:
                    raise ValueError(msg)
                continue

            # Post-bake budget enforcement: roll back if actual size pushed library past budget
            used_after = measure_library_bytes(self.library_root)
            if used_after > self.budget_bytes and safe_dir is not None:
                shutil.rmtree(safe_dir, ignore_errors=True)
                msg = (
                    f"library size budget exceeded after baking {rec.title!r}: "
                    f"actual total {_fmt_mb(used_after)} exceeds budget {_fmt_mb(self.budget_bytes)}"
                )
                with self._lock:
                    it["status"] = "refused_budget"
                    it["error"] = msg
                    it["seconds"] = round(time.monotonic() - t0, 3)
                    self._save()
                _emit()
                if raise_on_budget:
                    raise BudgetExceededError(msg)
                break

            with self._lock:
                it["status"] = "done"
                it["slug"] = res_slug
                it["video_bytes"] = int(getattr(res, "video_bytes", 0) or 0)
                it["seconds"] = round(getattr(res, "seconds", time.monotonic() - t0), 3)
                it["error"] = None
                self._save()
            _emit()

        return self.progress()
