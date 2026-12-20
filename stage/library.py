"""The Stage clip library index: a SQLite cache over the loopkit sidecars, plus the performer's own marks.

This module is a search index and a small store for user data (stars, user tags, a colour label). It is not a
loader, a decoder or a file manager: it never writes, moves or deletes a clip, a sidecar or any file inside the
library folder, and it never opens a video. The sidecars (<slug>.loop.json) are the source of truth for everything
about a clip. The database only caches them so a browser can filter thousands of clips quickly, and it can always
be rebuilt by scanning the folder again.

User data is the exception. Stars, user tags and colour live only in the database, in tables keyed by the clip's
sidecar id. Those tables are never dropped: a schema change rebuilds the cache tables and keeps them, and a
corrupt database file is moved aside (with a timestamped name) and its user tables are copied into the fresh file
when they can still be read.

Threads: every thread gets its own SQLite connection (the database is in WAL mode, so searches in request threads
run beside a rescan in a background thread) and every write goes through one lock in short transactions.
"""
import json
import os
import re
import shutil
import sqlite3
import threading
import time
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from loopkit import library as _lk_library
from loopkit import sidecar as _lk_sidecar

SCHEMA_VERSION = 2          # 2: kind and playback_json (long clips, loopkit FORMAT.md "Long clips")
COLORS = ("none", "red", "orange", "yellow", "green", "blue", "purple", "pink")
ORDERS = ("recent", "name", "stars")
MAX_STARS = 5
MAX_USER_TAGS = _lk_sidecar.MAX_TAGS
MAX_TAG_LEN = _lk_sidecar.MAX_TAG_LEN
MAX_QUERY_WORDS = 40       # more distinct words than this cannot all be found in one clip's text
MAX_QUERY_TAGS = 2 * MAX_USER_TAGS
_BATCH = 200               # clips per write transaction during a rescan
_WORD = re.compile(r"[^\W_]+")


def fts5_available() -> bool:
    """True when this Python's sqlite was built with FTS5."""
    try:
        con = sqlite3.connect(":memory:")
        try:
            con.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
            return True
        finally:
            con.close()
    except sqlite3.Error:
        return False


@dataclass(frozen=True)
class ClipRecord:
    id: str
    slug: str
    video: Path
    thumbnail: Optional[Path]
    width: int
    height: int
    fps: Tuple[int, int]
    frames: int
    beats: float
    bpm: float
    duration_s: float
    loop_closure: str
    alpha: str
    codec: str
    tags: Tuple[str, ...]            # sidecar tags followed by the user's own tags
    palette: Tuple[str, ...]
    source: Optional[str]            # provenance program: "loopkit.ingest", "loopkit.from_recording", ...
    stars: int
    color: str
    missing: bool
    mtime: float                     # sidecar modification time, seconds since the epoch
    user_tags: Tuple[str, ...] = ()  # the part of `tags` that came from the user (these can be removed)
    source_name: Optional[str] = None
    root: Optional[Path] = field(default=None, compare=False, repr=False)
    kind: str = "loop"               # "long": a whole video that plays on time (loopkit FORMAT.md "Long clips")
    playback: Optional[dict] = field(default=None, compare=False)   # the sidecar's cleaned playback object

    @property
    def is_long(self) -> bool:
        return self.kind == "long"

    def slot_clip(self) -> dict:
        """The clip description the composition model's slot_set command takes (stage.model, "clip"). A long clip, or
        a clip with a playback object (a natural loop), also says how it wants to be played: kind, play, protect."""
        out = dict(id=self.id, name=self.slug.replace("-", " ").title(), beats=float(self.beats),
                   frames=int(self.frames), fps=self.fps[0] / self.fps[1])
        if self.is_long:
            out["kind"] = "long"
        if self.is_long or self.playback:
            pb = self.playback or _lk_sidecar.playback_of({"kind": self.kind})
            out["play"], out["protect"] = pb["mode"], bool(pb["protect"])
        return out

    def as_dict(self) -> dict:
        """JSON-safe values; paths are strings relative to the library root with forward slashes."""
        def rel(p: Optional[Path]) -> Optional[str]:
            if p is None:
                return None
            if self.root is not None:
                try:
                    return Path(p).relative_to(self.root).as_posix()
                except ValueError:
                    pass
            return Path(p).as_posix()

        return {
            "id": self.id, "slug": self.slug, "video": rel(self.video), "thumbnail": rel(self.thumbnail),
            "width": self.width, "height": self.height, "fps": [self.fps[0], self.fps[1]], "frames": self.frames,
            "beats": self.beats, "bpm": self.bpm, "duration_s": self.duration_s,
            "loop_closure": self.loop_closure, "alpha": self.alpha, "codec": self.codec,
            "tags": list(self.tags), "user_tags": list(self.user_tags), "palette": list(self.palette),
            "source": self.source, "source_name": self.source_name, "stars": self.stars, "color": self.color,
            "missing": self.missing, "mtime": self.mtime, "kind": self.kind,
            "playback": dict(self.playback) if self.playback else None,
        }


@dataclass
class RescanResult:
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    missing: int = 0                 # clips in the index whose sidecar is not on disk now (total, not just new)
    errors: List[Tuple[str, str]] = field(default_factory=list)      # from loopkit scan: clip left out
    warnings: List[Tuple[str, str]] = field(default_factory=list)    # from loopkit scan: clip kept
    problems: List[Tuple[str, str]] = field(default_factory=list)    # found here: duplicate ids
    db_reset: Optional[str] = None   # set when the database was rebuilt or replaced before this scan
    root_missing: bool = False       # the library folder is not there (unplugged drive?): nothing was changed
    elapsed_s: float = 0.0

    @property
    def indexed(self) -> int:
        return self.added + self.updated + self.unchanged

    def as_dict(self) -> dict:
        return {"added": self.added, "updated": self.updated, "unchanged": self.unchanged, "missing": self.missing,
                "indexed": self.indexed, "errors": [list(e) for e in self.errors],
                "warnings": [list(w) for w in self.warnings], "problems": [list(p) for p in self.problems],
                "db_reset": self.db_reset, "root_missing": self.root_missing, "elapsed_s": round(self.elapsed_s, 4)}


# ------------------------------------------------------------------ small helpers

def clean_tags(tags) -> List[str]:
    """Tags cleaned the way loopkit cleans sidecar tags (stripped, lowercase, at most 24 characters, no repeats)."""
    if tags is None:
        return []
    if isinstance(tags, str):
        tags = [tags]
    return _lk_sidecar.clean_tags([t for t in tags if isinstance(t, str)])


def words(text) -> List[str]:
    """Lowercase alphanumeric words of `text`, in order, without repeats. Punctuation never reaches SQL."""
    seen: Dict[str, None] = {}
    for w in _WORD.findall(str(text).lower()):
        seen.setdefault(w)
    return list(seen)


def _search_text(slug, tags, user_tags, program, source_name) -> str:
    parts = [slug, *tags, *user_tags, program or "", source_name or ""]
    return " " + " ".join(words(" ".join(parts)))


def _like_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class _Conn:
    """Owns one sqlite connection and closes it when the owning thread (and so this object) goes away."""

    def __init__(self, con: sqlite3.Connection):
        self.con = con

    def close(self) -> None:
        try:
            self.con.close()
        except sqlite3.Error:
            pass

    def __del__(self):
        self.close()


_DERIVED = ("clip_fts", "clip_tag", "clips")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS user (
    clip_id TEXT PRIMARY KEY, stars INTEGER NOT NULL DEFAULT 0, color TEXT NOT NULL DEFAULT 'none');
CREATE TABLE IF NOT EXISTS user_tag (
    clip_id TEXT NOT NULL, tag TEXT NOT NULL, PRIMARY KEY (clip_id, tag)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS user_tag_tag ON user_tag(tag);
CREATE TABLE IF NOT EXISTS clips (
    rid INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, slug TEXT NOT NULL, rel_sidecar TEXT NOT NULL,
    rel_video TEXT NOT NULL, rel_thumb TEXT, width INTEGER, height INTEGER, fps_num INTEGER, fps_den INTEGER,
    frames INTEGER, beats REAL, bpm REAL, duration_s REAL, loop_closure TEXT, alpha TEXT, codec TEXT,
    tags_json TEXT NOT NULL, palette_json TEXT NOT NULL, source TEXT, source_name TEXT,
    search_text TEXT NOT NULL, sc_mtime_ns INTEGER NOT NULL, sc_size INTEGER NOT NULL, missing INTEGER NOT NULL DEFAULT 0,
    kind TEXT NOT NULL DEFAULT 'loop', playback_json TEXT);
CREATE INDEX IF NOT EXISTS clips_slug ON clips(slug);
CREATE INDEX IF NOT EXISTS clips_missing ON clips(missing);
CREATE INDEX IF NOT EXISTS clips_beats ON clips(beats);
CREATE TABLE IF NOT EXISTS clip_tag (
    clip_id TEXT NOT NULL, tag TEXT NOT NULL, PRIMARY KEY (clip_id, tag)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS clip_tag_tag ON clip_tag(tag);
"""
_FTS_DDL = "CREATE VIRTUAL TABLE IF NOT EXISTS clip_fts USING fts5(text, tokenize='unicode61 remove_diacritics 0')"


class Library:
    """Index of one loop library folder. See the module docstring. Safe to use from several threads.

    The library folder must exist (FileNotFoundError otherwise) unless create=True; the index never makes it.
    close() waits for calls that are running in other threads, then closes every connection. After that every
    call from any thread raises RuntimeError("library is closed"); close() itself is idempotent."""

    def __init__(self, library_root, db_path=None, *, use_fts: Optional[bool] = None, create: bool = False):
        self.root = Path(library_root)
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
        elif not self.root.is_dir():
            raise FileNotFoundError(f"library folder not found: {self.root} (pass create=True to make it)")
        self.db_path = Path(db_path) if db_path is not None else self.root / ".stage" / "index.sqlite"
        self._want_fts = (fts5_available() if use_fts is None else bool(use_fts and fts5_available()))
        self._local = threading.local()
        self._conns: "weakref.WeakSet[_Conn]" = weakref.WeakSet()
        self._conns_lock = threading.Lock()
        self._write_lock = threading.RLock()
        self._rescan_lock = threading.Lock()
        self._closed = False
        self._cond = threading.Condition()
        self._active = 0                     # public calls in flight (close waits for them)
        self._depth = threading.local()      # this thread's nesting, so a call may use another call
        self._has_fts_table = False
        self._pending_reset: Optional[str] = None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._open_database()

    # ------------------------------------------------------------ connections and lifecycle

    @property
    def fts_active(self) -> bool:
        """True when text search uses FTS5 (False means the LIKE fallback)."""
        return self._want_fts and self._has_fts_table

    def _new_connection(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=30, isolation_level=None, check_same_thread=False)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA busy_timeout=30000")
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        return con

    @contextmanager
    def _guard(self):
        """Wraps every public call: refuses to start once closed, and lets close() wait until it is done."""
        depth = getattr(self._depth, "n", 0)
        with self._cond:
            if self._closed and depth == 0:
                raise RuntimeError("library is closed")
            self._active += 1
        self._depth.n = depth + 1
        try:
            yield
        finally:
            self._depth.n = depth
            with self._cond:
                self._active -= 1
                self._cond.notify_all()

    def _db(self) -> sqlite3.Connection:
        holder = getattr(self._local, "holder", None)
        if holder is None:
            holder = _Conn(self._new_connection())
            self._local.holder = holder
            with self._conns_lock:
                self._conns.add(holder)
        return holder.con

    def close(self) -> None:
        own = getattr(self._depth, "n", 0)
        with self._cond:
            if self._closed:
                return
            self._closed = True
            while self._active > own:            # let calls running in other threads finish first
                self._cond.wait()
        with self._conns_lock:
            holders = list(self._conns)
            self._conns.clear()
        for h in holders:
            h.close()
        self._local = threading.local()

    def __enter__(self) -> "Library":
        return self

    def __exit__(self, et, ev, tb) -> None:
        self.close()

    # ------------------------------------------------------------ opening, rebuilding, salvaging

    def _probe(self) -> Tuple[str, Optional[str]]:
        """('new'|'ok'|'schema'|'corrupt', detail) for the file on disk, using a throwaway connection."""
        if not self.db_path.exists() or self.db_path.stat().st_size == 0:
            return "new", None
        con = None
        try:
            con = sqlite3.connect(str(self.db_path), timeout=30)
            qc = con.execute("PRAGMA quick_check").fetchall()
            if [r[0] for r in qc] != ["ok"]:
                return "corrupt", "integrity check failed"
            has_meta = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'").fetchone()
            if not has_meta:
                return "schema", "no schema version table"
            row = con.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
            try:
                ver = int(row[0]) if row else None
            except (TypeError, ValueError):
                ver = None
            if ver != SCHEMA_VERSION:
                return "schema", f"schema version {row[0] if row else 'missing'} -> {SCHEMA_VERSION}"
            return "ok", None
        except sqlite3.DatabaseError as e:
            return "corrupt", str(e)
        finally:
            if con is not None:
                con.close()

    def _salvage_user_data(self, path: Path) -> Tuple[list, list]:
        stars, tags = [], []
        con = None
        try:
            con = sqlite3.connect(str(path), timeout=5)
            try:
                stars = [tuple(r) for r in con.execute("SELECT clip_id, stars, color FROM user")]
            except sqlite3.Error:
                pass
            try:
                tags = [tuple(r) for r in con.execute("SELECT clip_id, tag FROM user_tag")]
            except sqlite3.Error:
                pass
        except sqlite3.Error:
            pass
        finally:
            if con is not None:
                con.close()
        return stars, tags

    def _move_aside(self) -> Path:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        dest = self.db_path.with_name(f"{self.db_path.name}.corrupt-{stamp}")
        n = 1
        while dest.exists():
            n += 1
            dest = self.db_path.with_name(f"{self.db_path.name}.corrupt-{stamp}-{n}")
        os.replace(self.db_path, dest)
        for suffix in ("-wal", "-shm"):
            extra = Path(str(self.db_path) + suffix)
            if extra.exists():
                try:
                    os.replace(extra, Path(str(dest) + suffix))
                except OSError:
                    try:
                        extra.unlink()
                    except OSError:
                        pass
        return dest

    def _open_database(self) -> None:
        state, detail = self._probe()
        salvaged: Tuple[list, list] = ([], [])
        if state == "corrupt":
            salvaged = self._salvage_user_data(self.db_path)
            dest = self._move_aside()
            self._pending_reset = f"corrupt database moved aside to {dest.name} ({detail}); started a fresh index"
        con = self._db()
        with self._write_lock:
            if state == "schema":
                con.execute("BEGIN IMMEDIATE")
                for t in _DERIVED:
                    try:
                        con.execute(f"DROP TABLE IF EXISTS {t}")
                    except sqlite3.Error:
                        pass
                con.execute("COMMIT")
                self._pending_reset = f"schema changed ({detail}); index rebuilt, user data kept"
            con.executescript(_SCHEMA)
            exists = con.execute("SELECT 1 FROM sqlite_master WHERE name='clip_fts'").fetchone() is not None
            if not exists and self._want_fts:
                try:
                    con.execute(_FTS_DDL)
                    con.execute("INSERT INTO clip_fts(rowid, text) SELECT rid, search_text FROM clips")
                    exists = True
                except sqlite3.Error:
                    exists = False
            self._has_fts_table = exists
            con.execute("BEGIN IMMEDIATE")
            con.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)", (str(SCHEMA_VERSION),))
            for cid, stars, color in salvaged[0]:
                try:
                    con.execute("INSERT OR IGNORE INTO user(clip_id, stars, color) VALUES(?,?,?)",
                                (str(cid), self._safe_stars(stars), color if color in COLORS else "none"))
                except sqlite3.Error:
                    pass
            for cid, tag in salvaged[1]:
                try:
                    con.execute("INSERT OR IGNORE INTO user_tag(clip_id, tag) VALUES(?,?)", (str(cid), str(tag)))
                except sqlite3.Error:
                    pass
            con.execute("COMMIT")

    @staticmethod
    def _safe_stars(v) -> int:
        return v if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= MAX_STARS else 0

    # ------------------------------------------------------------ rescan

    def rescan(self) -> RescanResult:
        """Scan the folder with loopkit, update the index, and report what changed and what looked wrong.
        When the library folder is not there (an unplugged drive) nothing is changed: the result has
        root_missing=True and the cached records keep being served."""
        with self._guard():
            return self._rescan()

    def _root_gone(self, con, t0) -> RescanResult:
        res = RescanResult(root_missing=True)
        res.missing = con.execute("SELECT COUNT(*) FROM clips WHERE missing=1").fetchone()[0]
        res.elapsed_s = time.perf_counter() - t0
        return res

    def _rescan(self) -> RescanResult:
        t0 = time.perf_counter()
        with self._rescan_lock:
            con = self._db()
            if not self.root.is_dir():
                return self._root_gone(con, t0)
            res = RescanResult()
            scan = _lk_library.scan(self.root)
            if not self.root.is_dir():                   # it went away while scanning
                return self._root_gone(con, t0)
            res.db_reset, self._pending_reset = self._pending_reset, None
            res.errors, res.warnings = list(scan.errors), list(scan.warnings)

            existing = {r["id"]: r for r in con.execute(
                "SELECT id, rel_sidecar, sc_mtime_ns, sc_size, missing FROM clips")}
            by_id: Dict[str, list] = {}
            for clip in scan.clips:
                by_id.setdefault(clip.data["id"], []).append(clip)
            chosen = []
            for cid, group in by_id.items():
                pick = group[0]
                if len(group) > 1:
                    old = existing.get(cid)
                    if old is not None:
                        for g in group:
                            if g.rel_sidecar == old["rel_sidecar"]:
                                pick = g
                                break
                    for g in group:
                        if g is not pick:
                            res.problems.append((g.rel_sidecar, f"duplicate id {cid}: already indexed from "
                                                 f"{pick.rel_sidecar}; this folder was not indexed"))
                chosen.append(pick)
            chosen.sort(key=lambda c: c.rel_sidecar)

            todo = []
            for clip in chosen:
                cid = clip.data["id"]
                try:
                    st = os.stat(self.root / clip.rel_sidecar)
                except OSError:
                    continue  # vanished between scan and stat; the next scan will sort it out
                old = existing.get(cid)
                if (old is not None and not old["missing"] and old["rel_sidecar"] == clip.rel_sidecar
                        and old["sc_mtime_ns"] == st.st_mtime_ns and old["sc_size"] == st.st_size):
                    res.unchanged += 1
                else:
                    todo.append((clip, st, old is None))

            for i in range(0, len(todo), _BATCH):
                with self._write_lock:
                    con.execute("BEGIN IMMEDIATE")
                    try:
                        for clip, st, is_new in todo[i:i + _BATCH]:
                            self._upsert(con, clip, st)
                            if is_new:
                                res.added += 1
                            else:
                                res.updated += 1
                        con.execute("COMMIT")
                    except BaseException:
                        con.execute("ROLLBACK")
                        raise

            seen = {c.data["id"] for c in chosen}
            gone = [cid for cid, r in existing.items() if cid not in seen and not r["missing"]]
            if gone:
                with self._write_lock:
                    con.execute("BEGIN IMMEDIATE")
                    try:
                        for j in range(0, len(gone), 500):
                            part = gone[j:j + 500]
                            con.execute(f"UPDATE clips SET missing=1 WHERE id IN ({','.join('?' * len(part))})", part)
                        con.execute("COMMIT")
                    except BaseException:
                        con.execute("ROLLBACK")
                        raise
            res.missing = con.execute("SELECT COUNT(*) FROM clips WHERE missing=1").fetchone()[0]
            res.elapsed_s = time.perf_counter() - t0
            return res

    def _upsert(self, con, clip, st) -> None:
        d = clip.data
        # read the user's tags here, inside the write transaction, so a set_user made while the scan ran is kept
        utags = [r[0] for r in con.execute("SELECT tag FROM user_tag WHERE clip_id=? ORDER BY tag", (d["id"],))]
        prov = d.get("provenance") or {}
        program, source_name = prov.get("program"), prov.get("source_name")
        tags = list(d["tags"])
        text = _search_text(clip.slug, tags, utags, program, source_name)
        con.execute(
            """INSERT INTO clips(id, slug, rel_sidecar, rel_video, rel_thumb, width, height, fps_num, fps_den, frames,
                   beats, bpm, duration_s, loop_closure, alpha, codec, tags_json, palette_json, source, source_name,
                   search_text, sc_mtime_ns, sc_size, missing, kind, playback_json)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?,?)
               ON CONFLICT(id) DO UPDATE SET slug=excluded.slug, rel_sidecar=excluded.rel_sidecar,
                   rel_video=excluded.rel_video, rel_thumb=excluded.rel_thumb, width=excluded.width,
                   height=excluded.height, fps_num=excluded.fps_num, fps_den=excluded.fps_den,
                   frames=excluded.frames, beats=excluded.beats, bpm=excluded.bpm, duration_s=excluded.duration_s,
                   loop_closure=excluded.loop_closure, alpha=excluded.alpha, codec=excluded.codec,
                   tags_json=excluded.tags_json, palette_json=excluded.palette_json, source=excluded.source,
                   source_name=excluded.source_name, search_text=excluded.search_text,
                   sc_mtime_ns=excluded.sc_mtime_ns, sc_size=excluded.sc_size, missing=0, kind=excluded.kind,
                   playback_json=excluded.playback_json""",
            (d["id"], clip.slug, clip.rel_sidecar, clip.rel_video, clip.rel_thumbnail, d["width"], d["height"],
             d["fps"]["num"], d["fps"]["den"], d["frames"], float(d["beats"]), d["bpm"], d["duration_s"],
             d["loop_closure"], d["alpha"], d["codec"], json.dumps(tags), json.dumps(d["palette"]), program,
             source_name, text, st.st_mtime_ns, st.st_size, _lk_sidecar.kind_of(d),
             json.dumps(_lk_sidecar.playback_of(d)) if "playback" in d or _lk_sidecar.kind_of(d) == "long" else None))
        rid = con.execute("SELECT rid FROM clips WHERE id=?", (d["id"],)).fetchone()[0]
        con.execute("DELETE FROM clip_tag WHERE clip_id=?", (d["id"],))
        con.executemany("INSERT OR IGNORE INTO clip_tag(clip_id, tag) VALUES(?,?)", [(d["id"], t) for t in tags])
        self._fts_put(con, rid, text)

    def _fts_put(self, con, rid: int, text: str) -> None:
        if self._has_fts_table:
            con.execute("DELETE FROM clip_fts WHERE rowid=?", (rid,))
            con.execute("INSERT INTO clip_fts(rowid, text) VALUES(?,?)", (rid, text))

    # ------------------------------------------------------------ reading

    def _records(self, rows) -> List[ClipRecord]:
        con = self._db()
        ids = [r["id"] for r in rows]
        utags: Dict[str, List[str]] = {}
        for j in range(0, len(ids), 500):
            part = ids[j:j + 500]
            for t in con.execute(f"SELECT clip_id, tag FROM user_tag WHERE clip_id IN ({','.join('?' * len(part))})"
                                 " ORDER BY tag", part):
                utags.setdefault(t["clip_id"], []).append(t["tag"])
        out = []
        for r in rows:
            own = tuple(json.loads(r["tags_json"]))
            mine = tuple(t for t in utags.get(r["id"], []) if t not in own)
            folder = self.root
            beats = r["beats"]
            out.append(ClipRecord(
                id=r["id"], slug=r["slug"], video=folder / r["rel_video"],
                thumbnail=(folder / r["rel_thumb"]) if r["rel_thumb"] else None,
                width=r["width"], height=r["height"], fps=(r["fps_num"], r["fps_den"]), frames=r["frames"],
                beats=int(beats) if float(beats).is_integer() else beats, bpm=r["bpm"], duration_s=r["duration_s"],
                loop_closure=r["loop_closure"], alpha=r["alpha"], codec=r["codec"], tags=own + mine,
                palette=tuple(json.loads(r["palette_json"])), source=r["source"], stars=r["u_stars"],
                color=r["u_color"], missing=bool(r["missing"]), mtime=r["sc_mtime_ns"] / 1e9, user_tags=mine,
                source_name=r["source_name"], root=folder, kind=r["kind"] or "loop",
                playback=json.loads(r["playback_json"]) if r["playback_json"] else None))
        return out

    _SELECT = ("SELECT c.*, COALESCE(u.stars, 0) AS u_stars, COALESCE(u.color, 'none') AS u_color "
               "FROM clips c LEFT JOIN user u ON u.clip_id = c.id")

    def get(self, clip_id) -> Optional[ClipRecord]:
        with self._guard():
            if not isinstance(clip_id, str):
                return None
            rows = self._db().execute(self._SELECT + " WHERE c.id = ?", (clip_id,)).fetchall()
            return self._records(rows)[0] if rows else None

    def search(self, text="", tags=(), any_tags=(), beats=None, source=None, limit=200, offset=0,
               include_missing=False, order="recent") -> List[ClipRecord]:
        """Clips matching every given filter. Every value reaches SQLite as a parameter."""
        with self._guard():
            return self._search(text, tags, any_tags, beats, source, limit, offset, include_missing, order)

    def _search(self, text, tags, any_tags, beats, source, limit, offset, include_missing, order) -> List[ClipRecord]:
        if order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}, got {order!r}")
        built = self._filters(text, tags, any_tags, beats, source, include_missing)
        limit, offset = max(0, int(limit)), max(0, int(offset))
        if limit == 0 or built is None:
            return []

        where, params = built
        order_sql = {"recent": "c.sc_mtime_ns DESC, c.slug", "name": "c.slug",
                     "stars": "COALESCE(u.stars, 0) DESC, c.slug"}[order]
        sql = self._SELECT + (" WHERE " + " AND ".join(where) if where else "") + \
            f" ORDER BY {order_sql} LIMIT ? OFFSET ?"
        params += [limit, offset]
        try:
            rows = self._db().execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            if not (self.fts_active and text.strip()) or getattr(self._local, "force_like", False):
                raise
            # the FTS tokenizer disagreed with ours about some character: redo this one query with LIKE
            return self._search_like_retry(text, tags, any_tags, beats, source, limit, offset, include_missing, order)
        return self._records(rows)


    def _filters(self, text, tags, any_tags, beats, source, include_missing):
        """(where clauses, params) for the search filters, or None when nothing can match."""
        lo = hi = None
        exact = None
        if beats is not None:
            if isinstance(beats, (tuple, list)):
                if len(beats) != 2:
                    raise ValueError("beats range must be (lo, hi)")
                lo, hi = beats
                for v in (lo, hi):
                    if v is not None and not self._is_number(v):
                        raise ValueError(f"beats range values must be numbers, got {v!r}")
            elif self._is_number(beats):
                exact = float(beats)
            else:
                raise ValueError(f"beats must be a number or a (lo, hi) range, got {beats!r}")
        where: List[str] = []
        params: list = []
        if not include_missing:
            where.append("c.missing = 0")

        text = "" if text is None else str(text)
        if text.strip():
            toks = words(text)
            if not toks or len(toks) > MAX_QUERY_WORDS:
                return None  # punctuation only, or more words than any clip can hold: nothing can match
            where.append(self._text_clause(toks, params))

        want = []
        for t in tags or ():
            if isinstance(t, str) and t.strip():
                t = t.strip().lower()
                if len(t) > MAX_TAG_LEN:
                    return None  # no clip can carry a tag this long
                if t not in want:
                    want.append(t)
        if len(want) > MAX_QUERY_TAGS:
            return None
        for t in want:
            where.append("EXISTS (SELECT 1 FROM clip_tag x WHERE x.clip_id = c.id AND x.tag = ? UNION ALL "
                         "SELECT 1 FROM user_tag y WHERE y.clip_id = c.id AND y.tag = ?)")
            params += [t, t]
        anyl, asked = [], False
        for t in any_tags or ():
            if isinstance(t, str) and t.strip():
                asked = True
                t = t.strip().lower()
                if len(t) <= MAX_TAG_LEN and t not in anyl and len(anyl) < MAX_QUERY_TAGS:
                    anyl.append(t)          # the first MAX_QUERY_TAGS count: more would overflow SQLite's variable limit
        if asked and not anyl:
            return None  # every wanted tag is too long to exist
        if anyl:
            marks = ",".join("?" * len(anyl))
            where.append(f"(EXISTS (SELECT 1 FROM clip_tag x WHERE x.clip_id = c.id AND x.tag IN ({marks})) OR "
                         f"EXISTS (SELECT 1 FROM user_tag y WHERE y.clip_id = c.id AND y.tag IN ({marks})))")
            params += anyl + anyl

        if exact is not None:
            where.append("ABS(c.beats - ?) < 1e-9")
            params.append(exact)
        if lo is not None:
            where.append("c.beats >= ?")
            params.append(float(lo))
        if hi is not None:
            where.append("c.beats <= ?")
            params.append(float(hi))
        if source is not None:
            where.append("c.source = ? COLLATE NOCASE")
            params.append(str(source))

        return where, params

    def count(self, text="", tags=(), any_tags=(), beats=None, source=None, include_missing=False) -> int:
        """How many clips match the same filters as `search`, without reading the records."""
        with self._guard():
            built = self._filters(text, tags, any_tags, beats, source, include_missing)
            if built is None:
                return 0
            where, params = built
            sql = "SELECT COUNT(*) FROM clips c" + (" WHERE " + " AND ".join(where) if where else "")
            try:
                return int(self._db().execute(sql, params).fetchone()[0])
            except sqlite3.OperationalError:
                if not (self.fts_active and str(text or "").strip()) or getattr(self._local, "force_like", False):
                    raise
                self._local.force_like = True
                try:
                    return self.count(text, tags, any_tags, beats, source, include_missing)
                finally:
                    self._local.force_like = False

    @staticmethod
    def _is_number(v) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v

    def _like_clause(self, toks: List[str], params: list) -> str:
        for t in toks:
            params.append("% " + _like_escape(t) + "%")
        return " AND ".join(["c.search_text LIKE ? ESCAPE '\\'"] * len(toks))

    def _text_clause(self, toks: List[str], params: list) -> str:
        if self.fts_active and not getattr(self._local, "force_like", False):
            params.append(" ".join(f'"{t}"*' for t in toks))
            return "c.rid IN (SELECT rowid FROM clip_fts WHERE clip_fts MATCH ?)"
        return self._like_clause(toks, params)

    def _search_like_retry(self, *args) -> List[ClipRecord]:
        self._local.force_like = True
        try:
            return self.search(*args)
        finally:
            self._local.force_like = False

    # ------------------------------------------------------------ user data

    def set_user(self, clip_id, stars=None, add_tags=(), remove_tags=(), color=None) -> ClipRecord:
        """Change the user's own marks for a clip. Raises ValueError for bad values and KeyError for an unknown id."""
        with self._guard():
            return self._set_user(clip_id, stars, add_tags, remove_tags, color)

    def _set_user(self, clip_id, stars, add_tags, remove_tags, color) -> ClipRecord:
        if stars is not None and not (isinstance(stars, int) and not isinstance(stars, bool)
                                      and 0 <= stars <= MAX_STARS):
            raise ValueError(f"stars must be a whole number from 0 to {MAX_STARS}, got {stars!r}")
        if color is not None and color not in COLORS:
            raise ValueError(f"color must be one of {COLORS}, got {color!r}")
        add, rem = clean_tags(add_tags), set(clean_tags(remove_tags))
        con = self._db()
        with self._write_lock:
            row = con.execute("SELECT rid, slug, tags_json, source, source_name FROM clips WHERE id=?",
                              (clip_id if isinstance(clip_id, str) else "",)).fetchone()
            if row is None:
                raise KeyError(clip_id)
            con.execute("BEGIN IMMEDIATE")
            try:
                con.execute("INSERT OR IGNORE INTO user(clip_id) VALUES(?)", (clip_id,))
                if stars is not None:
                    con.execute("UPDATE user SET stars=? WHERE clip_id=?", (stars, clip_id))
                if color is not None:
                    con.execute("UPDATE user SET color=? WHERE clip_id=?", (color, clip_id))
                for t in rem:
                    con.execute("DELETE FROM user_tag WHERE clip_id=? AND tag=?", (clip_id, t))
                have = {r[0] for r in con.execute("SELECT tag FROM user_tag WHERE clip_id=?", (clip_id,))}
                for t in add:
                    if t not in have and len(have) < MAX_USER_TAGS:
                        con.execute("INSERT INTO user_tag(clip_id, tag) VALUES(?,?)", (clip_id, t))
                        have.add(t)
                text = _search_text(row["slug"], json.loads(row["tags_json"]), sorted(have), row["source"],
                                    row["source_name"])
                con.execute("UPDATE clips SET search_text=? WHERE rid=?", (text, row["rid"]))
                self._fts_put(con, row["rid"], text)
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise
        return self.get(clip_id)

    def all_tags(self, include_missing: bool = False) -> Dict[str, int]:
        """tag -> number of clips carrying it (sidecar and user tags together), most used first."""
        miss = "" if include_missing else " WHERE c.missing = 0"
        with self._guard():
            return self._all_tags(miss)

    def _all_tags(self, miss) -> Dict[str, int]:
        rows = self._db().execute(
            "SELECT t.tag AS tag, COUNT(*) AS n FROM (SELECT clip_id, tag FROM clip_tag UNION "
            "SELECT clip_id, tag FROM user_tag) t JOIN clips c ON c.id = t.clip_id" + miss +
            " GROUP BY t.tag ORDER BY n DESC, t.tag").fetchall()
        return {r["tag"]: r["n"] for r in rows}

    def stats(self) -> dict:
        with self._guard():
            return self._stats()

    def _stats(self) -> dict:
        con = self._db()
        r = con.execute("SELECT COUNT(*) AS n, COALESCE(SUM(duration_s), 0) AS dur FROM clips WHERE missing=0").fetchone()
        missing = con.execute("SELECT COUNT(*) FROM clips WHERE missing=1").fetchone()[0]
        starred = con.execute("SELECT COUNT(*) FROM clips c JOIN user u ON u.clip_id=c.id "
                              "WHERE c.missing=0 AND u.stars>0").fetchone()[0]
        sources = {(s["source"] or "unknown"): s["n"] for s in con.execute(
            "SELECT source, COUNT(*) AS n FROM clips WHERE missing=0 GROUP BY source ORDER BY n DESC")}
        return {"clips": r["n"], "missing": missing, "starred": starred, "duration_s": r["dur"],
                "tags": len(self.all_tags()), "sources": sources, "fts": self.fts_active,
                "schema_version": SCHEMA_VERSION, "db_path": str(self.db_path)}
