"""stage.library: SQLite index over loopkit sidecars, search, user data, rebuilds and thread safety."""
import json
import os
import shutil
import sqlite3
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import library as lk_lib  # noqa: E402
from loopkit import sidecar as lk_sc  # noqa: E402
from stage import library as sl  # noqa: E402

REAL_LIBRARY = Path(__file__).resolve().parents[2] / "library"
FTS_MODES = [True, False]


def make_clip(root, slug, *, tags=(), beats=4, program="loopkit.ingest", source_name=None, clip_id=None,
              width=64, height=48, thumb=True):
    """Write a valid clip folder (sidecar from loopkit, tiny placeholder video and thumbnail). Returns the id."""
    p = lk_lib.clip_paths(root, slug)
    p.dir.mkdir(parents=True, exist_ok=True)
    p.video.write_bytes(b"not really a video")
    if thumb:
        p.thumbnail.write_bytes(b"not really a jpeg")
    cid = clip_id or str(uuid.uuid4())
    data = lk_sc.new_sidecar(
        video=p.video_name, width=width, height=height, fps={"num": 24, "den": 1}, frames=int(beats * 12),
        beats=beats, codec="hap", tags=list(tags), thumbnail=p.thumbnail_name if thumb else None, id=cid,
        palette=["#112233", "#445566"],
        provenance={"program": program, "source_name": source_name})
    lk_sc.save(p.sidecar, data)
    return cid


def bump(root, slug, seconds=5):
    sc = lk_lib.clip_paths(root, slug).sidecar
    st = sc.stat()
    os.utime(sc, ns=(st.st_atime_ns, st.st_mtime_ns + seconds * 10 ** 9))


@pytest.fixture(params=FTS_MODES, ids=["fts5", "like"])
def fts(request):
    if request.param and not sl.fts5_available():
        pytest.skip("FTS5 not available in this sqlite")
    return request.param


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "lib"
    r.mkdir()
    return r


@pytest.fixture
def lib(root, tmp_path, fts):
    with sl.Library(root, db_path=tmp_path / "idx.sqlite", use_fts=fts) as L:
        yield L


@pytest.fixture
def filled(root, lib):
    ids = {
        "cockpit-flight": make_clip(root, "cockpit-flight", tags=["ingest", "veo"], beats=16,
                                    source_name="gemini_generated_video_3a.mp4"),
        "neon-rain": make_clip(root, "neon-rain", tags=["rain", "city"], beats=8, program="loopkit.from_recording"),
        "kaleido-beads": make_clip(root, "kaleido-beads", tags=["kaleido", "veo"], beats=4, source_name="Beads Set"),
        "slow-ocean": make_clip(root, "slow-ocean", tags=["ocean", "city"], beats=32),
    }
    lib.rescan()
    return ids


def slugs(records):
    return [r.slug for r in records]


# ---------------------------------------------------------------- records

def test_record_fields_and_as_dict(root, lib):
    cid = make_clip(root, "one-clip", tags=["a", "b"], beats=8, source_name="src.mp4")
    lib.rescan()
    r = lib.get(cid)
    assert r.id == cid and r.slug == "one-clip"
    assert r.video == root / "clips" / "one-clip" / "one-clip.mov" and r.video.exists()
    assert r.thumbnail == root / "clips" / "one-clip" / "one-clip.jpg"
    assert (r.width, r.height) == (64, 48)
    assert r.fps == (24, 1) and r.frames == 96 and r.beats == 8
    assert r.bpm == pytest.approx(120.0) and r.duration_s == pytest.approx(4.0)
    assert r.loop_closure == "exact" and r.alpha == "none" and r.codec == "hap"
    assert r.tags == ("a", "b") and r.palette == ("#112233", "#445566")
    assert r.source == "loopkit.ingest"
    assert r.stars == 0 and r.color == "none" and r.missing is False and r.mtime > 0
    with pytest.raises(Exception):
        r.stars = 3  # frozen
    d = r.as_dict()
    json.dumps(d)
    assert d["video"] == "clips/one-clip/one-clip.mov"
    assert d["thumbnail"] == "clips/one-clip/one-clip.jpg"
    assert d["fps"] == [24, 1] and d["tags"] == ["a", "b"]
    assert ":" not in d["video"] and "\\" not in d["video"]


def test_record_without_thumbnail(root, lib):
    cid = make_clip(root, "bare", thumb=False)
    lib.rescan()
    r = lib.get(cid)
    assert r.thumbnail is None and r.as_dict()["thumbnail"] is None


def test_get_unknown_returns_none(lib):
    assert lib.get(str(uuid.uuid4())) is None
    assert lib.get("") is None
    assert lib.get("'; drop table clips; --") is None


def test_default_db_path(root):
    make_clip(root, "x-clip")
    with sl.Library(root) as L:
        assert L.db_path == root / ".stage" / "index.sqlite"
        L.rescan()
    assert (root / ".stage" / "index.sqlite").exists()


# ---------------------------------------------------------------- rescan

def test_rescan_counts(root, lib):
    make_clip(root, "aaa")
    make_clip(root, "bbb")
    r1 = lib.rescan()
    assert (r1.added, r1.updated, r1.unchanged, r1.missing) == (2, 0, 0, 0)
    r2 = lib.rescan()
    assert (r2.added, r2.updated, r2.unchanged, r2.missing) == (0, 0, 2, 0)
    bump(root, "aaa")
    make_clip(root, "ccc")
    r3 = lib.rescan()
    assert (r3.added, r3.updated, r3.unchanged, r3.missing) == (1, 1, 1, 0)
    assert r3.errors == [] and r3.problems == []


def test_rescan_picks_up_sidecar_change(root, lib):
    cid = make_clip(root, "aaa", tags=["one"])
    lib.rescan()
    make_clip(root, "aaa", tags=["two"], clip_id=cid)
    bump(root, "aaa")
    lib.rescan()
    assert lib.get(cid).tags == ("two",)
    assert slugs(lib.search(tags=["one"])) == []
    assert slugs(lib.search(text="two")) == ["aaa"]


def test_rescan_reports_scan_errors_and_warnings(root, lib):
    make_clip(root, "good")
    make_clip(root, "nothumb")
    lk_lib.clip_paths(root, "nothumb").thumbnail.unlink()
    (root / "clips" / "Bad Name").mkdir()
    res = lib.rescan()
    assert res.added == 2
    assert any("Bad Name" in p for p, _ in res.errors)
    assert any("nothumb" in p for p, _ in res.warnings)


def test_missing_clip_keeps_user_data_and_returns(root, tmp_path, lib):
    cid = make_clip(root, "aaa", tags=["x"])
    make_clip(root, "bbb")
    lib.rescan()
    lib.set_user(cid, stars=4, add_tags=["mine"], color="red")
    stash = tmp_path / "stash"
    shutil.move(str(root / "clips" / "aaa"), str(stash))
    res = lib.rescan()
    assert res.missing == 1 and res.unchanged == 1
    r = lib.get(cid)
    assert r.missing is True and r.stars == 4 and "mine" in r.tags
    assert slugs(lib.search()) == ["bbb"]
    assert set(slugs(lib.search(include_missing=True))) == {"aaa", "bbb"}
    assert "x" not in lib.all_tags()
    assert lib.stats()["missing"] == 1
    shutil.move(str(stash), str(root / "clips" / "aaa"))
    res = lib.rescan()
    assert res.missing == 0
    r = lib.get(cid)
    assert r.missing is False and r.stars == 4 and r.color == "red"
    assert slugs(lib.search(tags=["mine"])) == ["aaa"]


def test_duplicate_id_reported_and_first_indexed(root, lib):
    cid = make_clip(root, "aaa-first")
    make_clip(root, "bbb-copy", clip_id=cid)
    make_clip(root, "ccc-other")
    res = lib.rescan()
    assert res.added == 2
    assert len(res.problems) == 1
    assert "bbb-copy" in res.problems[0][0] and "duplicate" in res.problems[0][1].lower()
    assert lib.get(cid).slug == "aaa-first"
    assert sorted(slugs(lib.search())) == ["aaa-first", "ccc-other"]
    # stable on the next scan
    res = lib.rescan()
    assert res.unchanged == 2 and len(res.problems) == 1


def test_duplicate_keeps_the_already_indexed_location(root, lib):
    cid = make_clip(root, "bbb-orig")
    lib.rescan()
    make_clip(root, "aaa-copy", clip_id=cid)  # sorts first but arrives later
    res = lib.rescan()
    assert lib.get(cid).slug == "bbb-orig"
    assert len(res.problems) == 1 and "aaa-copy" in res.problems[0][0]


def test_renamed_folder_keeps_id_and_user_data(root, lib):
    cid = make_clip(root, "old-name")
    lib.rescan()
    lib.set_user(cid, stars=2)
    shutil.rmtree(root / "clips" / "old-name")
    make_clip(root, "new-name", clip_id=cid)
    res = lib.rescan()
    assert (res.added, res.updated, res.missing) == (0, 1, 0)
    r = lib.get(cid)
    assert r.slug == "new-name" and r.stars == 2


def test_rescan_empty_or_absent_library(tmp_path, fts):
    (tmp_path / "nothing").mkdir()      # a library root must exist now (see test_missing_root_is_an_error_...)
    with sl.Library(tmp_path / "nothing", db_path=tmp_path / "i.sqlite", use_fts=fts) as L:
        res = L.rescan()
        assert (res.added, res.updated, res.unchanged, res.missing) == (0, 0, 0, 0)
        assert L.search() == []
        assert L.stats()["clips"] == 0


def test_rescan_result_as_dict(root, lib):
    make_clip(root, "aaa")
    d = lib.rescan().as_dict()
    json.dumps(d)
    assert d["added"] == 1


def test_300_clips_unchanged_rescan_is_fast(root, tmp_path):
    for i in range(300):
        make_clip(root, f"clip-{i:04d}", tags=["t%d" % (i % 7)])
    with sl.Library(root, db_path=tmp_path / "big.sqlite") as L:
        first = L.rescan()
        assert first.added == 300
        t0 = time.perf_counter()
        second = L.rescan()
        dt = time.perf_counter() - t0
        assert second.unchanged == 300 and second.added == second.updated == 0
        assert dt < 3.0, dt
        t0 = time.perf_counter()
        assert len(L.search(text="clip-00", limit=500)) == 100
        assert time.perf_counter() - t0 < 1.0


# ---------------------------------------------------------------- search

def test_search_all_and_ordering(filled, lib):
    assert slugs(lib.search(order="name")) == ["cockpit-flight", "kaleido-beads", "neon-rain", "slow-ocean"]
    assert len(lib.search()) == 4


def test_search_text_slug_tag_source_case_insensitive(filled, lib):
    assert slugs(lib.search(text="COCKPIT")) == ["cockpit-flight"]
    assert slugs(lib.search(text="rain")) == ["neon-rain"]
    assert slugs(lib.search(text="kaleido")) == ["kaleido-beads"]
    assert slugs(lib.search(text="gemini")) == ["cockpit-flight"]
    assert slugs(lib.search(text="BEADS SET")) == ["kaleido-beads"]


def test_search_prefix_and_all_words_must_match(filled, lib):
    assert slugs(lib.search(text="cock")) == ["cockpit-flight"]
    assert slugs(lib.search(text="cock fli")) == ["cockpit-flight"]
    assert lib.search(text="cockpit ocean") == []
    assert slugs(lib.search(text="veo", order="name")) == ["cockpit-flight", "kaleido-beads"]
    assert lib.search(text="ockpit") == []  # prefix, not substring


def test_search_blank_text_means_everything_but_punctuation_means_nothing(filled, lib):
    assert len(lib.search(text="   ")) == 4
    assert lib.search(text="%") == []
    assert lib.search(text="*") == []
    assert lib.search(text="___") == []


def test_search_tags_all_and_any(filled, lib):
    assert slugs(lib.search(tags=["veo"], order="name")) == ["cockpit-flight", "kaleido-beads"]
    assert slugs(lib.search(tags=["veo", "ingest"])) == ["cockpit-flight"]
    assert lib.search(tags=["veo", "ocean"]) == []
    assert slugs(lib.search(tags=["VEO "], order="name")) == ["cockpit-flight", "kaleido-beads"]
    assert slugs(lib.search(any_tags=["rain", "ocean"], order="name")) == ["neon-rain", "slow-ocean"]
    assert slugs(lib.search(tags=["city"], any_tags=["rain", "veo"])) == ["neon-rain"]
    assert lib.search(any_tags=["nonexistent"]) == []


def test_search_beats_exact_and_range(filled, lib):
    assert slugs(lib.search(beats=16)) == ["cockpit-flight"]
    assert slugs(lib.search(beats=16.0)) == ["cockpit-flight"]
    assert slugs(lib.search(beats=(4, 8), order="name")) == ["kaleido-beads", "neon-rain"]
    assert slugs(lib.search(beats=(16, None))) == ["cockpit-flight"] or \
        set(slugs(lib.search(beats=(16, None)))) == {"cockpit-flight", "slow-ocean"}
    assert set(slugs(lib.search(beats=(None, 8)))) == {"kaleido-beads", "neon-rain"}
    assert lib.search(beats=3) == []
    with pytest.raises(ValueError):
        lib.search(beats="eight")


def test_search_source(filled, lib):
    assert slugs(lib.search(source="loopkit.from_recording")) == ["neon-rain"]
    assert len(lib.search(source="loopkit.ingest")) == 3
    assert lib.search(source="nope") == []


def test_search_limit_offset_order(filled, lib):
    names = ["cockpit-flight", "kaleido-beads", "neon-rain", "slow-ocean"]
    assert slugs(lib.search(order="name", limit=2)) == names[:2]
    assert slugs(lib.search(order="name", limit=2, offset=2)) == names[2:]
    assert lib.search(limit=0) == []
    assert lib.search(offset=99) == []
    lib.set_user(filled["slow-ocean"], stars=5)
    lib.set_user(filled["neon-rain"], stars=3)
    assert slugs(lib.search(order="stars"))[:2] == ["slow-ocean", "neon-rain"]
    with pytest.raises(ValueError):
        lib.search(order="random; drop table clips")


def test_search_recent_orders_by_sidecar_mtime(root, lib):
    make_clip(root, "older")
    make_clip(root, "newer")
    bump(root, "newer", 100)
    lib.rescan()
    assert slugs(lib.search(order="recent")) == ["newer", "older"]


HOSTILE = [
    "it's", "\"", "\"\"", "'", "';--", "a'b\"c", "100%", "%", "_", "\\", "a\\b", "NEAR(a b)", "a AND b", "a OR b",
    "NOT a", "a*", "*", "^a", "col:val", "text:cockpit", "(", ")", "( a", "-", "- a", "a -b", "{a}", "[a]",
    "x" * 10000, "a " * 5000, "\x00", "cock\x00pit", "é", "🙂", "/*", "*/", "; DROP TABLE clips; --",
]


@pytest.mark.parametrize("bad", HOSTILE)
def test_hostile_text_never_raises_or_matches_wrongly(filled, lib, bad):
    res = lib.search(text=bad)
    assert lib.stats()["clips"] == 4  # tables intact
    # none of these strings is a word in any clip, so nothing may match
    assert res == [] or bad.strip() == ""


@pytest.mark.parametrize("bad", HOSTILE)
def test_hostile_tags_source_never_raise(filled, lib, bad):
    assert lib.search(tags=[bad]) == []
    assert lib.search(any_tags=[bad]) == []
    assert lib.search(source=bad) == []
    assert len(lib.search(any_tags=[bad, "veo"])) == 2
    assert lib.stats()["clips"] == 4


def test_hostile_user_data_values(filled, lib):
    cid = filled["neon-rain"]
    lib.set_user(cid, add_tags=["it's", "100%", "a\"b", "x" * 5000])
    assert lib.get(cid).tags[-1] != "x" * 5000
    assert slugs(lib.search(tags=["it's"])) == ["neon-rain"]
    assert slugs(lib.search(tags=["100%"])) == ["neon-rain"]
    assert slugs(lib.search(text="100")) == ["neon-rain"]
    assert lib.stats()["clips"] == 4


def test_search_text_does_not_treat_like_wildcards_specially(root, lib):
    make_clip(root, "ab-clip")
    make_clip(root, "a-b-clip")
    lib.rescan()
    assert lib.search(text="%") == []
    assert set(slugs(lib.search(text="a_"))) == {"ab-clip", "a-b-clip"}  # underscore is a separator, not a wildcard
    assert slugs(lib.search(text="ab")) == ["ab-clip"]


def test_search_finds_user_tags_and_stale_user_tags_vanish(filled, lib):
    cid = filled["slow-ocean"]
    lib.set_user(cid, add_tags=["Sunset"])
    assert slugs(lib.search(text="sunset")) == ["slow-ocean"]
    assert slugs(lib.search(tags=["sunset"])) == ["slow-ocean"]
    lib.set_user(cid, remove_tags=["sunset"])
    assert lib.search(text="sunset") == []
    assert lib.search(tags=["sunset"]) == []


# ---------------------------------------------------------------- user data

def test_set_user_stars_color_tags(filled, lib):
    cid = filled["cockpit-flight"]
    r = lib.set_user(cid, stars=3, color="blue", add_tags=["  Fav ", "fav", "second"])
    assert r.stars == 3 and r.color == "blue"
    assert r.tags == ("ingest", "veo", "fav", "second")
    assert r.user_tags == ("fav", "second")
    r = lib.set_user(cid, remove_tags=["FAV"])
    assert r.user_tags == ("second",)
    assert r.stars == 3  # untouched when None
    r = lib.set_user(cid, stars=0, color="none")
    assert r.stars == 0 and r.color == "none"
    # a user tag equal to a sidecar tag is not listed twice
    r = lib.set_user(cid, add_tags=["veo"])
    assert r.tags.count("veo") == 1


def test_set_user_validation(filled, lib):
    cid = filled["cockpit-flight"]
    for bad in (-1, 6, 2.5, "3", True):
        with pytest.raises(ValueError):
            lib.set_user(cid, stars=bad)
    with pytest.raises(ValueError):
        lib.set_user(cid, color="chartreuse")
    with pytest.raises(KeyError):
        lib.set_user(str(uuid.uuid4()), stars=1)
    assert lib.get(cid).stars == 0
    assert set(sl.COLORS) >= {"none", "red", "orange", "yellow", "green", "blue", "purple", "pink"}
    for c in sl.COLORS:
        lib.set_user(cid, color=c)
    # junk tags are dropped, not stored
    r = lib.set_user(cid, add_tags=["", "   ", "x" * 40, 5, None])
    assert r.user_tags == ()


def test_set_user_tag_limit(filled, lib):
    cid = filled["cockpit-flight"]
    r = lib.set_user(cid, add_tags=[f"t{i}" for i in range(100)])
    assert len(r.user_tags) <= lk_sc.MAX_TAGS


def test_all_tags_counts(filled, lib):
    lib.set_user(filled["neon-rain"], add_tags=["veo"])
    tags = lib.all_tags()
    assert tags["veo"] == 3 and tags["city"] == 2 and tags["rain"] == 1
    lib.set_user(filled["cockpit-flight"], add_tags=["veo"])  # already a sidecar tag there: counted once
    assert lib.all_tags()["veo"] == 3
    assert list(tags.values()) == sorted(tags.values(), reverse=True)


def test_stats(filled, lib):
    lib.set_user(filled["neon-rain"], stars=2)
    s = lib.stats()
    json.dumps(s)
    assert s["clips"] == 4 and s["missing"] == 0 and s["starred"] == 1
    assert s["sources"]["loopkit.ingest"] == 3
    assert s["duration_s"] == pytest.approx(sum(r.duration_s for r in lib.search()))
    assert s["fts"] == lib.fts_active


# ---------------------------------------------------------------- database lifecycle

def test_user_data_survives_schema_rebuild(root, tmp_path, fts):
    db = tmp_path / "idx.sqlite"
    cid = make_clip(root, "aaa", tags=["a"])
    with sl.Library(root, db_path=db, use_fts=fts) as L:
        L.rescan()
        L.set_user(cid, stars=5, add_tags=["keeper"], color="green")
    con = sqlite3.connect(db)
    con.execute("UPDATE meta SET value='0' WHERE key='schema_version'")
    con.commit()
    con.close()
    with sl.Library(root, db_path=db, use_fts=fts) as L:
        res = L.rescan()
        assert res.db_reset and "schema" in res.db_reset.lower()
        assert res.added == 1
        r = L.get(cid)
        assert (r.stars, r.color, r.user_tags) == (5, "green", ("keeper",))
        assert slugs(L.search(text="keeper")) == ["aaa"]
        assert L.rescan().db_reset is None


def test_corrupt_database_moved_aside_and_reported(root, tmp_path, fts):
    db = tmp_path / "idx.sqlite"
    make_clip(root, "aaa")
    db.write_bytes(b"this is definitely not an sqlite file" * 200)
    with sl.Library(root, db_path=db, use_fts=fts) as L:
        res = L.rescan()
        assert res.db_reset and "corrupt" in res.db_reset.lower()
        assert res.added == 1
        assert slugs(L.search()) == ["aaa"]
        assert L.rescan().db_reset is None
    aside = [p for p in tmp_path.iterdir() if p.name.startswith("idx.sqlite.corrupt-")]
    assert len(aside) == 1
    assert aside[0].read_bytes().startswith(b"this is definitely")


def test_corrupt_database_salvages_user_data_when_readable(root, tmp_path, fts):
    db = tmp_path / "idx.sqlite"
    cid = make_clip(root, "aaa")
    with sl.Library(root, db_path=db, use_fts=fts) as L:
        L.rescan()
        L.set_user(cid, stars=4, add_tags=["keeper"])
    con = sqlite3.connect(db)
    con.execute("UPDATE meta SET value='garbage' WHERE key='schema_version'")  # not an int: treated as mismatch
    con.commit()
    con.close()
    with sl.Library(root, db_path=db, use_fts=fts) as L:
        L.rescan()
        assert L.get(cid).stars == 4


def test_database_in_wal_mode_with_schema_version(root, tmp_path):
    db = tmp_path / "idx.sqlite"
    with sl.Library(root, db_path=db):
        pass
    con = sqlite3.connect(db)
    assert con.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert int(con.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0]) == sl.SCHEMA_VERSION
    con.close()


def test_fts_unavailable_falls_back(root, tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "fts5_available", lambda: False)
    make_clip(root, "aaa-clip", tags=["x"])
    with sl.Library(root, db_path=tmp_path / "i.sqlite") as L:
        L.rescan()
        assert L.fts_active is False
        assert slugs(L.search(text="aaa")) == ["aaa-clip"]


def test_same_database_works_in_both_modes(root, tmp_path):
    if not sl.fts5_available():
        pytest.skip("no FTS5")
    db = tmp_path / "i.sqlite"
    cid = make_clip(root, "aaa-clip")
    with sl.Library(root, db_path=db, use_fts=True) as L:
        L.rescan()
    with sl.Library(root, db_path=db, use_fts=False) as L:  # writes still keep the fts table current
        L.set_user(cid, add_tags=["fresh"])
        assert slugs(L.search(text="fresh")) == ["aaa-clip"]
    with sl.Library(root, db_path=db, use_fts=True) as L:
        assert slugs(L.search(text="fresh")) == ["aaa-clip"]


def test_close_and_context_manager(root, tmp_path):
    L = sl.Library(root, db_path=tmp_path / "i.sqlite")
    L.close()
    L.close()  # idempotent
    with pytest.raises(RuntimeError):
        L.search()
    with sl.Library(root, db_path=tmp_path / "i.sqlite") as L2:
        assert L2.search() == []
    with pytest.raises(RuntimeError):
        L2.rescan()


# ---------------------------------------------------------------- threads

def test_concurrent_search_during_rescan(root, tmp_path, fts):
    n = 60
    for i in range(n):
        make_clip(root, f"clip-{i:03d}", tags=["common", "t%d" % (i % 5)])
    errors = []
    stop = threading.Event()
    with sl.Library(root, db_path=tmp_path / "i.sqlite", use_fts=fts) as L:
        L.rescan()

        def searcher(k):
            try:
                while not stop.is_set():
                    got = L.search(text="clip", limit=500)
                    assert len(got) == n, len(got)
                    assert len(L.search(tags=["common"], limit=500)) == n
                    L.get(got[0].id)
                    L.all_tags()
                    L.stats()
                    if k == 0:
                        L.set_user(got[k].id, stars=k % 6)
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

        threads = [threading.Thread(target=searcher, args=(k,)) for k in range(4)]
        for t in threads:
            t.start()
        try:
            for rnd in range(6):
                for i in range(0, n, 3):
                    bump(root, f"clip-{i:03d}", rnd + 1)
                res = L.rescan()
                assert res.updated == 20 and res.unchanged == 40, (res.updated, res.unchanged)
        finally:
            stop.set()
            for t in threads:
                t.join(30)
    assert errors == []


def test_concurrent_rescans_serialise(root, tmp_path):
    for i in range(20):
        make_clip(root, f"clip-{i:03d}")
    errors = []
    with sl.Library(root, db_path=tmp_path / "i.sqlite") as L:
        def go():
            try:
                for _ in range(3):
                    L.rescan()
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))
        ts = [threading.Thread(target=go) for _ in range(3)]
        [t.start() for t in ts]
        [t.join(60) for t in ts]
        assert errors == []
        assert L.stats()["clips"] == 20


# ---------------------------------------------------------------- review fixes

def test_user_tag_added_during_a_rescan_is_not_lost_from_text_search(root, lib, monkeypatch):
    cid = make_clip(root, "race-clip", tags=["a"])
    lib.rescan()
    bump(root, "race-clip")                                     # the next rescan must rewrite this clip
    real_scan, real_stat, armed, fired = lk_lib.scan, os.stat, [False], [False]

    def scan(*a, **k):
        out = real_scan(*a, **k)
        armed[0] = True
        return out

    def stat(path, *a, **k):
        if armed[0] and not fired[0] and str(path).endswith(".loop.json"):
            fired[0] = True                                     # the user tags a clip between read and write
            lib.set_user(cid, add_tags=["latecomer"])
        return real_stat(path, *a, **k)

    monkeypatch.setattr(lk_lib, "scan", scan)
    monkeypatch.setattr(os, "stat", stat)
    res = lib.rescan()
    monkeypatch.undo()
    assert fired[0] and res.updated == 1
    assert "latecomer" in lib.get(cid).tags
    assert [r.id for r in lib.search(tags=["latecomer"])] == [cid]
    assert [r.id for r in lib.search(text="latecomer")] == [cid]


def test_missing_root_is_an_error_unless_create_is_passed(tmp_path):
    gone = tmp_path / "nope"
    with pytest.raises(FileNotFoundError):
        sl.Library(gone)
    with pytest.raises(FileNotFoundError):
        sl.Library(gone, db_path=tmp_path / "i.sqlite")
    assert not gone.exists()
    with sl.Library(gone, create=True) as L:
        assert gone.is_dir() and L.search() == []


def test_rescan_when_the_root_vanishes_keeps_the_index(root, tmp_path, fts):
    with sl.Library(root, db_path=tmp_path / "i.sqlite", use_fts=fts) as L:
        cid = make_clip(root, "drive-clip")
        assert L.rescan().added == 1
        moved = tmp_path / "moved"
        root.rename(moved)
        res = L.rescan()
        assert res.root_missing is True and res.added == res.updated == res.unchanged == 0
        assert res.as_dict()["root_missing"] is True
        assert L.get(cid).missing is False and [r.id for r in L.search()] == [cid]
        moved.rename(root)
        res = L.rescan()
        assert res.root_missing is False and res.unchanged == 1 and res.missing == 0


def test_close_waits_for_in_flight_calls_and_later_calls_raise(root, tmp_path, monkeypatch):
    L = sl.Library(root, db_path=tmp_path / "i.sqlite")
    make_clip(root, "busy")
    L.rescan()
    inside, go, out = threading.Event(), threading.Event(), {}
    real = sl.Library._records

    def slow(self, rows):
        inside.set()
        go.wait(10)
        return real(self, rows)

    monkeypatch.setattr(sl.Library, "_records", slow)

    def reader():
        try:
            out["r"] = L.search()
        except BaseException as e:      # noqa: BLE001
            out["e"] = e

    t = threading.Thread(target=reader)
    t.start()
    assert inside.wait(10)
    c = threading.Thread(target=L.close)
    c.start()
    c.join(0.3)
    assert c.is_alive()                  # close waits for the search that is still running
    go.set()
    t.join(10)
    c.join(10)
    assert not c.is_alive() and "e" not in out and len(out["r"]) == 1
    for call in (L.search, L.stats, L.all_tags, L.rescan, lambda: L.get("x")):
        with pytest.raises(RuntimeError, match="closed"):
            call()
    L.close()


def test_slot_clip_is_what_the_model_needs(root, lib):
    cid = make_clip(root, "neon-rain-city", beats=8)
    lib.rescan()
    c = lib.get(cid).slot_clip()
    assert c == dict(id=cid, name="Neon Rain City", beats=8.0, frames=96, fps=24.0)
    assert isinstance(c["beats"], float) and isinstance(c["frames"], int) and isinstance(c["fps"], float)
    json.dumps(c)


# ---------------------------------------------------------------- smoke on the real library (read-only)

@pytest.mark.skipif(not any((REAL_LIBRARY / "clips").glob("*/*.mov")) or
                    not any("loopkit.ingest" in p.read_text(encoding="utf-8", errors="replace")
                            for p in (REAL_LIBRARY / "clips").glob("*/*.loop.json")),
                    reason="no real library with ingested clips here (a fresh checkout has an empty one)")
def test_smoke_real_library_read_only(tmp_path):
    before = sorted(str(p.relative_to(REAL_LIBRARY)) for p in REAL_LIBRARY.rglob("*"))
    with sl.Library(REAL_LIBRARY, db_path=tmp_path / "real.sqlite") as L:
        res = L.rescan()
        recs = L.search(limit=1000)
        assert len(recs) >= 1
        assert any(r.source == "loopkit.ingest" for r in recs)
        assert all(r.video.exists() for r in recs)
        assert len(recs) == res.added
        for r in recs:
            json.dumps(r.as_dict())
        assert L.rescan().unchanged == len(recs)
    after = sorted(str(p.relative_to(REAL_LIBRARY)) for p in REAL_LIBRARY.rglob("*"))
    assert before == after


def test_any_tags_with_a_huge_list_does_not_blow_the_sql_variable_limit(filled, lib):
    many = [f"t{i}" for i in range(20000)] + ["rain"]
    res = lib.search(any_tags=many)                      # used to raise sqlite3.OperationalError
    assert isinstance(res, list)
    many2 = ["rain"] + [f"t{i}" for i in range(20000)]
    assert slugs(lib.search(any_tags=many2)) == ["neon-rain"]


def test_count_matches_search_without_reading_records(filled, lib, monkeypatch):
    for kw in (dict(), dict(text="a"), dict(tags=["neon"]), dict(any_tags=["x", "y"]), dict(beats=4), dict(beats=(2, 8)),
               dict(source="loopkit.ingest"), dict(tags=["no-such-tag"]), dict(text="!!!")):
        assert lib.count(**kw) == len(lib.search(limit=1_000_000, **kw)), kw
    monkeypatch.setattr(lib, "_records", lambda rows: (_ for _ in ()).throw(AssertionError("records were built")))
    assert lib.count() >= 1
