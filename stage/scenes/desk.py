"""Room scenes in Stage: saving what is on the wall, putting a scene onto the mapping that is there now, and going back.

    command {op: ...}  render thread:   save {name, private?, proportion?}      look {id, main?} (id null: no more)      put {id, main?, unit?}      back      rename {id, name}      remove {id}
                       files {id} (null: no more)      mark {sha, private} what may be passed on      share {id, private}      export {id}
    take(path)         any thread: an archive that somebody gave; frame()            render thread, every frame: what the worker has got ready is done here, all at once
    packet(), text     what others read; picture(id) the still of a scene, picture(None) how the scene that is looked at would look here

Files: <state>/scenes/<id>.json the scenes, <id>.jpg what the program picture was then; <state>/scenes/before/<time>.json what was there before one was put on, the newest ten. The very first of them is never dropped: whoever tries twenty scenes
still comes back to where the evening began.

A scene plays on layers of its own in the deck "Room scenes" (model.scene_put). The main output only."""
import copy
import json
import threading
import time
import zlib

from ..clock import LAUNCH_UNITS
from ..model import SCENE_DECK
from ..play.desk import AI
from . import files as F
from . import pack as P
from . import picture as V

KEEP, MOST = 10, 200
AI_OPS = ("look", "save", "put", "back", "stop")      # what an agent may do when the person asked for it; never: marks, giving away, files, renaming, deleting
FITTING = "getting it ready for this room"
SUFFIX = ".json"


class Desk:
    def __init__(self, engine, folder):
        self.e, self.folder, self.lock = engine, folder, threading.Lock()
        self.cols, self.noted, self.noted_at = {}, None, 0.0              # column of the deck -> scene; the recording that has its note
        self.one, self.took, self.since, self.warm = threading.Lock(), None, 0.0, 0.0      # took: seconds that finding the shapes needed; warm: when somebody opened the list
        self.taking, self.reserved = threading.Lock(), set()
        self.done, self.busy, self.says, self.on, self.asked = [], "", [], None, 0      # done: what the worker hands to the render thread; on: (id, name) of the scene that was put on last
        self.packs, self.before = {}, []                                 # before: the ways back, oldest first: (path, what was there)
        self.rev, self.text = 0, ("", "{}")
        self.seen, self.jpg, self.stills, self.looking, self.look_at, self.known = None, None, {}, False, 0.0, (None, {})      # seen: what is looked at: {id, main, chosen, says, choices, rev, n}
        self.marks, self.files, self.out = F.Marks(folder / "marks.json"), None, {}      # files: {id, rows, gone, no}: of the scene whose files somebody looks through; out: id -> the archive that was made
        self.warmed, self.warming = None, False
        self._load()

    # ------------------------------------------------------------------ files
    def _load(self):
        for f in [f for f in sorted(self.folder.glob("*" + SUFFIX)) if f.name != "marks.json"][:MOST] if self.folder.is_dir() else ():
            try:
                self.packs[f.stem] = P.clean(json.loads(f.read_text(encoding="utf-8")))
            except (OSError, ValueError, RecursionError):
                continue                                                 # it stays on the disk, somebody may mend it
        for i in self.packs:
            try:
                self.stills[i] = (self.folder / (i + ".jpg")).read_bytes()
            except OSError:
                continue
        old = self.folder / "before"
        for f in sorted(old.glob("*" + SUFFIX)) if old.is_dir() else ():
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                if isinstance(d, dict) and isinstance(d.get("comp"), dict) and isinstance(d.get("surfaces"), list):
                    self.before.append((f, d))
            except (OSError, ValueError, RecursionError):
                continue
        self._changed()

    def _changed(self):
        self.rev += 1
        d = dict(scenes=[dict(id=i, name=p["name"], private=p["private"], tempo=p["tempo"], kind=p["main"]["kind"] if p["main"] else None, layers=len(p["layers"]), still=i in self.stills) for i, p in sorted(self.packs.items(), key=lambda x: x[1]["name"].lower())],
                 on=self.on[0] if self.on else None, back=len(self.before), before=self.before[-1][1].get("name") if self.before else None, says=self.says, busy=self.busy, about=self._about(), look={k: v for k, v in self.seen.items() if k != "rev"} if self.seen else None,
                 files=self.files, out={i: f.name for i, f in self.out.items() if i in self.packs})
        t = json.dumps(d)
        self.text = (f"{zlib.crc32(t.encode()):08x}", t)

    def _about(self):
        """Seconds that what is being got ready will take, roughly; None when nothing is."""
        return round(self.took or 8) if self.busy == FITTING else None

    def packet(self):
        return dict(rev=self.text[0], on=self.on[1] if self.on else None, back=len(self.before), busy=self.busy, says=self.says[:6])

    # ------------------------------------------------------------------ commands
    def command(self, c, who=None):
        op = c.get("op")
        fn = getattr(self, "_op_" + op, None) if isinstance(op, str) and op.isidentifier() else None
        if fn is None:
            raise ValueError("scene_pack: op is one of " + ", ".join(n[4:] for n in dir(self) if n.startswith("_op_")))
        if (who[0] if who else None) in AI:
            if op not in AI_OPS or who[0] == "assistant":
                raise ValueError("room scenes: this is for a person" + ("" if who[0] == "assistant" else f"; an agent may {', '.join(AI_OPS)}"))
            if op == "save":
                c = dict(c, private=True)                                # what an agent saves is private, whatever it says
        fn(c)
        self._changed()

    def _pack(self, c):
        i = c.get("id")
        if not isinstance(i, str) or i not in self.packs:
            raise ValueError("there is no such room scene")
        return i, self.packs[i]

    def _free(self):
        if self.busy:
            raise ValueError(f"still busy: {self.busy}")
        if self.e.showpilot.on:
            raise ValueError("the Full show is playing: stop it first, or it would change the scene at once")

    def _work(self, words, job):
        """job() beside the show; what it returns is called by the render thread."""
        self.busy, self.asked, self.since = words, self.asked + 1, time.monotonic()
        n = self.asked

        def run():
            try:
                then = job()
            except ValueError as ex:
                then = str(ex)
            except Exception as ex:                                      # noqa: BLE001  a strange file or shape must not leave it busy for ever
                then = f"that did not work ({type(ex).__name__})"
            with self.lock:
                self.done.append((n, then))
        self._thread(run)

    def picture(self, i=None):
        """Any thread."""
        return self.jpg if i is None else self.stills.get(i)

    def _still(self):
        """The program picture as it is now, small; None when nobody can say. It is made only while somebody asks, so the first answer may be an old one."""
        fn, end = getattr(self.e, "monitor_jpeg_at", None), time.monotonic() + 3.0
        while fn is not None and time.monotonic() < end:
            got = fn("output")
            if got is not None and got[1] < 1.0:
                return bytes(got[0])
            time.sleep(0.05)
        return None

    # ------------------------------------------------------------------ a look at it, before
    def _op_look(self, c):
        if c.get("id") is None:
            self.seen = self.jpg = None
            return
        i, _ = self._pack(c)
        main = c.get("main")
        if main is not None and (isinstance(main, bool) or not isinstance(main, int)):
            raise ValueError("main is the number of a surface")
        self.seen = dict(id=i, main=None, chosen=main, says=[], choices=[], rev=None, n=self.seen["n"] if self.seen else 0)
        self._look()

    def _look(self):
        """Works out the picture for self.seen and the mapping as it is."""
        want, sset, self.looking, self.look_at = self.seen, self._set(), True, time.monotonic()
        pack, still, rev, here = self.packs[want["id"]], self.stills.get(want["id"]), sset.rev, P.S.SurfaceSet.from_dict(copy.deepcopy(sset.to_dict()))

        def run():
            try:
                main = want["chosen"] if any(s["id"] == want["chosen"] for s in here.surfaces) else None
                seen = self._shapes(here, rev)
                f = P.fit(pack, here, main, seen)
                surfaces = f.surfaces or [P.S.new_surface(1, here.output, name="Picture")]
                got = dict(main=f.main, chosen=main, says=f.says, choices=V.choices(here, seen)), V.pack_jpg(V.draw(V.unpack_jpg(still), surfaces, here.output, f.main))
            except Exception as ex:                                      # noqa: BLE001  the picture is never worth more than the show
                got = dict(main=None, says=[str(ex)[:200] if isinstance(ex, ValueError) else f"The preview did not work ({type(ex).__name__})."], choices=[]), None
            with self.lock:
                self.done.append((None, (want, rev, *got)))
        self._thread(run)

    def _looked(self, want, rev, got, jpg):
        self.looking = False
        if want is self.seen:
            self.seen, self.jpg = dict(want, **got, rev=rev, n=want["n"] + 1), jpg
            self._changed()

    def private_now(self):
        """The names of the private scenes that play. A column that nobody remembers putting on counts as private."""
        e, out = self.e, []
        for _, d, col in self._playing():
            if d < len(e.comp.decks) and e.comp.decks[d].name == SCENE_DECK:
                p = self.packs.get(self.cols.get(col))
                if p is None or p["private"]:
                    out.append(p["name"] if p else "a room scene")
        return list(dict.fromkeys(out))

    def _note(self):
        """A recording of something private is allowed; a note beside the video says what it is."""
        if time.monotonic() - self.noted_at < 1.0:
            return
        self.noted_at = time.monotonic()
        fn, note = getattr(self.e, "recorder_state", None), getattr(self.e, "recorder_private", None)
        st = fn() if fn is not None and note is not None else None
        if not st or not st.get("active") or not st.get("file") or st["file"] == self.noted:
            return
        names = self.private_now()
        if names:
            self.noted = st["file"]
            note(st["file"], ["This video shows " + ", ".join(f'"{n}"' for n in names) + ", which is marked private.", "It is for you. Do not publish it, or pass it on, without the consent of whoever made what it shows."])

    def _op_open(self, c):
        """Somebody opened the list of room scenes: the shapes of this room are looked at already, so that putting one on is quick."""
        self.warm = time.monotonic()

    def _op_stop(self, c):
        """What is being got ready is dropped; nothing has changed yet."""
        if self.busy:
            self.asked, self.busy, self.says = self.asked + 1, "", ["Stopped. Nothing was changed."]

    def frame(self):
        self._note()
        if self.busy or self.warming or self.looking:
            self.e.mapping.room.things.want(self._set())
        if time.monotonic() - self.warm < 600.0 and self._set().surfaces and self.warmed != (id(self._set()), self._set().rev) and not self.warming:
            self.warmed, self.warming = (id(self._set()), self._set().rev), True
            here, rev = P.S.SurfaceSet.from_dict(copy.deepcopy(self._set().to_dict())), self._set().rev

            def run():
                try:
                    self._shapes(here, rev)
                except Exception:                                      # noqa: BLE001  it is tried again, and said, when somebody wants a scene
                    pass
                self.warming = False
            self._thread(run)
        s = self.seen
        if s is not None and not self.looking and s["rev"] != self._set().rev and time.monotonic() - self.look_at > 0.5:
            self._look() if s["id"] in self.packs else self._op_look({})      # another choice, or the mapping was changed while somebody looks
        if not self.done:
            return
        with self.lock:
            done, self.done = self.done, []
        for n, then in done:
            if n is None:
                self._looked(*then)
                continue
            if n != self.asked and n != -1:
                continue
            if n != -1:
                self.busy = ""
            try:
                if isinstance(then, str):
                    raise ValueError(then)
                then()
            except ValueError as ex:
                self.says = [str(ex)[:300]]
                self.e._err(0, "scene_pack", str(ex))
            self._changed()

    # ------------------------------------------------------------------ what is on the wall
    def _set(self):
        return self.e.mapping.outputs[0].set

    def _shapes(self, sset, rev):
        """A thread of ours: what is seen of each surface. The real things among them are found by stage.mapping.things, for the whole Stage and once for a mapping; here it is waited for, and what comes
        out is kept until the shapes change. Another picture on the same shapes changes nothing."""
        from ..mapping.nearfield import key_of
        key = key_of(sset)
        with self.one:
            if self.known[0] != key:
                t, finder, live = time.monotonic(), self.e.mapping.room.things, self._set()
                same = lambda: self._set() is live and live.rev == rev
                while sset.surfaces and same() and not finder.ready(live) and time.monotonic() - t < 60.0:
                    time.sleep(0.02)
                th = finder.now if sset.surfaces and same() and finder.ready(live) else None
                self.known = key, P.look_at(sset, th) if sset.surfaces else {}
                self.took = max(time.monotonic() - t, 0.2)
            return self.known[1]

    def _thread(self, fn):
        """Beside the show, and beside the engine's worker, which has files to write."""
        threading.Thread(target=fn, name="room-scenes", daemon=True).start()

    def _playing(self):
        """[(layer, deck, column)] of the cells that play."""
        return [(int(i), *p["cell"]) for i, p in sorted(self.e.transport.state()["playing"].items(), key=lambda x: int(x[0])) if p.get("cell")]

    def _op_save(self, c):
        self._free()
        name = P.S._name(c.get("name"))
        comp, layers = self.e.comp, []
        want = c.get("proportion") if isinstance(c.get("proportion"), list) else ()
        for l, d, k in self._playing():
            slot = comp.decks[d].slots.get((l, k))
            if slot is not None:
                layers.append(dict(layer=comp.layers[l].to_json(), slot=slot.to_json(), proportion=[p for p in want if isinstance(p, str)]))
        bank, rev, sset = comp.bank.to_json(), self._set().rev, P.S.SurfaceSet.from_dict(copy.deepcopy(self._set().to_dict()))
        if not layers and not sset.surfaces:
            raise ValueError("nothing plays and nothing is mapped: there is no scene to save yet")
        room, tempo, private = {k: v for k, v in bank.items() if k.startswith(P.ROOM)}, round(float(self.e._clock_state.bpm), 3) if self.e._clock_state is not None else None, c.get("private") is not False

        def job():
            p = P.clean(json.loads(json.dumps(P.capture(sset, layers, room, tempo, name, private, self._shapes(sset, rev)))))
            still = self._still()

            def then():
                if len(self.packs) >= MOST:
                    raise ValueError(f"there is room for {MOST} room scenes")
                i = self._new_id(name)
                self.packs[i] = p
                self._keep(i)
                if still:
                    self.stills[i] = still
                    self.e._post_job(lambda: self._keep_still(i, still))
                self.on, self.says = (i, name), [f'Saved as "{name}". It is private: nothing of it leaves this computer.' if private else f'Saved as "{name}".']
            return then
        self._work("saving", job)

    def _new_id(self, name):
        base = "".join(ch if ch.isascii() and ch.isalnum() else "-" for ch in name.lower()).strip("-")[:40] or "scene"
        base = "scene-marks" if base == "marks" else base                  # marks.json is another file
        i, n = base, 2
        while i in self.packs or i in self.reserved or (self.folder / (i + SUFFIX)).exists():
            i, n = f"{base}-{n}", n + 1
        return i

    def _keep_still(self, i, data):
        """Worker thread."""
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.folder / (i + ".jpg.tmp")
        tmp.write_bytes(data)
        tmp.replace(self.folder / (i + ".jpg"))

    def _keep(self, i):
        self.e._write(self.folder / (i + SUFFIX), copy.deepcopy(self.packs[i]), "scene_pack", 0)

    def _op_rename(self, c):
        i, p = self._pack(c)
        self.packs[i] = dict(p, name=P.S._name(c.get("name")))
        self._keep(i)

    def _op_remove(self, c):
        i, p = self._pack(c)
        del self.packs[i]
        self.stills.pop(i, None)
        self.out.pop(i, None)
        if self.files and self.files["id"] == i:
            self.files = None
        if self.seen and self.seen["id"] == i:
            self.seen = self.jpg = None
        if self.on and self.on[0] == i:
            self.on = None
        for f in (self.folder / (i + SUFFIX), self.folder / (i + ".jpg"), self.folder / "out" / (i + F.SUFFIX)):
            self.e._post_job(lambda f=f: f.unlink(missing_ok=True))
        self.says = [f'"{p["name"]}" is deleted.']

    # ------------------------------------------------------------------ given away, and got
    def _op_files(self, c):
        if c.get("id") is None:
            self.files = None
            return
        i, p = self._pack(c)
        self._list(i, p)

    def _list(self, i, p):
        self._work("looking through its files", lambda: self._listed(i, p, *F.needs(p, self.e)))

    def _listed(self, i, p, files, gone):
        """Worker thread. What the panel shows of them; places on the disk are not among it."""
        rows = [dict(name=f.name, kind=f.kind, mb=round(f.size / 1e6, 2), sha=f.sha, credit=f.credit, known=f.known, private=self.marks.private(f)) for f in files]
        got = dict(id=i, rows=rows, gone=gone, no=F.refusal(p, files, gone, self.marks))

        def then():
            self.files, self.says = got, []
        return then

    def _op_mark(self, c):
        """A person says whether a file may be passed on. It counts for these contents, wherever they are."""
        if not self.files or not any(f["sha"] == c.get("sha") for f in self.files["rows"]) or not isinstance(c.get("private"), bool):
            raise ValueError("there is no such file in the list")
        i, sha, private = self.files["id"], c["sha"], c["private"]

        def job():
            self.marks.say(sha, private)
            return self._listed(i, self.packs[i], *F.needs(self.packs[i], self.e))
        self._work("keeping that", job)

    def _op_share(self, c):
        i, p = self._pack(c)
        if not isinstance(c.get("private"), bool):
            raise ValueError("private is true or false")
        self.packs[i] = dict(p, private=c["private"])
        self._keep(i)
        self.out.pop(i, None)
        if self.files and self.files["id"] == i and not self.busy:
            self._list(i, self.packs[i])

    def _op_export(self, c):
        i, p = self._pack(c)
        still, out = self.stills.get(i), self.folder / "out" / (i + F.SUFFIX)

        def job():
            files, gone = F.needs(p, self.e)
            F.export(p, still, files, gone, out, self.marks)

            def then():
                if self.packs.get(i) is not p:
                    raise ValueError("the scene was changed meanwhile: once more, please")
                self.out[i], self.says = out, [f'"{p["name"]}" is one file now, with {len(files)} file{"s" * (len(files) != 1)} in it and their credits.']
            return then
        self._work("making one file of it", job)

    def archive(self, i):
        """Any thread: the file that was made of a scene, None when there is none or it became private since."""
        f, p = self.out.get(i), self.packs.get(i)
        return f if f is not None and p is not None and not p["private"] and f.is_file() else None

    def take(self, path):
        """Any thread but the render thread's: reads an archive and puts its files into the library. The scene then lies in the list, private, since it is somebody else's; nothing goes to the wall.
        Returns its name. ValueError in plain words."""
        p, still, files = F.read(path)
        with self.taking:
            i = self._new_id(p["name"])
            self.reserved.add(i)
        try:
            p = dict(F.install(p, files, path, self.e, i), private=True)
        except BaseException:
            self.reserved.discard(i)
            raise

        def then():
            self.reserved.discard(i)
            if len(self.packs) >= MOST:
                raise ValueError(f"there is room for {MOST} room scenes")
            self.packs[i] = p
            self._keep(i)
            if still:
                self.stills[i] = still
                self.e._post_job(lambda: self._keep_still(i, still))
            self.says = [f'"{p["name"]}" is in the list. It is private, because it is somebody else\'s.']
        with self.lock:
            self.done.append((-1, then))
        return p["name"]

    # ------------------------------------------------------------------ onto this room
    def _op_put(self, c):
        self._free()
        i, p = self._pack(c)
        main, unit = c.get("main"), c.get("unit", "now")
        if unit not in LAUNCH_UNITS:                                      # refused before anything begins
            raise ValueError("unit must be one of " + ", ".join(LAUNCH_UNITS))
        sset = self._set()
        rev, copy_ = sset.rev, P.S.SurfaceSet.from_dict(copy.deepcopy(sset.to_dict()))

        def job():
            f = P.fit(p, copy_, main, self._shapes(copy_, rev))
            return lambda: self._put(i, p, f, rev, unit)
        self._work(FITTING, job)

    def _put(self, i, p, f, rev, unit):
        e = self.e
        if self._set().rev != rev:
            raise ValueError("the mapping was changed meanwhile: put it on once more")
        self._remember(p["name"])
        layers = copy.deepcopy(p["layers"])
        for l in layers:
            for path in l["proportion"]:                                 # the drawing itself becomes wider or narrower, and looks right again
                v = (l["slot"].get("gen") or {}).get(path[4:])
                if isinstance(v, dict) and isinstance(v.get("base"), (int, float)):
                    v["base"] = v["base"] * f.stretch
        playing = self._playing()
        d, col, rows = e.comp.scene_put(dict(layers=layers, room=p["room"]))
        self.cols[col] = i
        if f.surfaces:
            e.mapping.command(dict(cmd="surf", op="replace", output=0, surfaces=f.surfaces))
        for l, *_ in playing:
            if l not in rows:
                e._cmd_stop_layer(0, dict(cmd="stop_layer", layer=l, unit=unit), None)
        for l in rows:
            e._cmd_launch_cell(0, dict(cmd="launch_cell", deck=d, layer=l, column=col, unit=unit), None)
        says = list(f.says)
        ids = [l["slot"]["clip"]["id"] for l in layers]
        gone = [l["slot"]["name"] for l, r in zip(layers, rows) if (s := e.comp.decks[d].slots.get((r, col))) is not None and P.is_gone(s)]
        if gone:
            says.append("Not on this computer, so it stays dark: " + ", ".join(gone) + ".")
        e._post_job(lambda: e._lookup_paths([x for x in ids if x not in e.clip_paths], notify=True))
        if p["tempo"] is not None and e.tempo_state()["source"] is None and abs(e.clock.bpm - p["tempo"]) > 0.01:
            e.clock.set_bpm(p["tempo"])
            says.append(f"Tempo: {p['tempo']:g} BPM.")
        self.on, self.says = (i, p["name"]), says

    # ------------------------------------------------------------------ back to before
    def _remember(self, name):
        e = self.e
        d = dict(version=1, at=time.strftime("%Y-%m-%d %H:%M"), name=name, was=list(self.on) if self.on else None, comp=json.loads(json.dumps(e.comp.to_json())), surfaces=copy.deepcopy(self._set().surfaces),
                 playing=[list(x) for x in self._playing()], tempo=float(e.clock.bpm), source=e.tempo_state()["source"])
        f = self.folder / "before" / (f"{time.time_ns():020d}" + SUFFIX)
        self.before.append((f, d))
        e._write(f, copy.deepcopy(d), "scene_pack", 0)
        while len(self.before) > KEEP:
            old, _ = self.before.pop(1)                                   # not the first: where the evening began
            e._post_job(lambda old=old: old.unlink(missing_ok=True))

    def _op_back(self, c):
        self._free()
        if not self.before:
            raise ValueError("there is nothing to go back to: no room scene was put on")
        e, (f, d) = self.e, self.before[-1]
        comp = P.md_check(d["comp"])                                      # first everything that can fail
        now = self._playing()
        e.comp.scene_back(comp)
        self.before.pop()
        e._post_job(lambda: f.unlink(missing_ok=True))
        if d["surfaces"]:
            e.mapping.command(dict(cmd="surf", op="replace", output=0, surfaces=d["surfaces"]))
        elif self._set().surfaces:
            e.mapping.command(dict(cmd="surf", op="clear", output=0))
        names = []
        wanted = [tuple(x) for x in d.get("playing", ()) if len(x) == 3 and x[0] < len(e.comp.layers) and x[1] < len(e.comp.decks)]
        for l, *_ in now:
            if l < len(e.comp.layers) and all(l != w[0] for w in wanted):
                e._cmd_stop_layer(0, dict(cmd="stop_layer", layer=l, unit="now"), None)
        for l, deck, col in wanted:
            s = e.comp.decks[deck].slots.get((l, col))
            if s is not None:
                e._cmd_launch_cell(0, dict(cmd="launch_cell", deck=deck, layer=l, column=col, unit="now"), None)
                names.append(s.name)
        back = [f"the mapping with {len(d['surfaces'])} shape{'s' * (len(d['surfaces']) != 1)}" if d["surfaces"] else "no mapping"]
        back.append(("what played, from its beginning: " + ", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")) if names else "nothing playing, as before")
        if d.get("source") is None and e.tempo_state()["source"] is None and isinstance(d.get("tempo"), (int, float)) and abs(e.clock.bpm - d["tempo"]) > 0.01:
            e.clock.set_bpm(d["tempo"])
            back.append(f"{d['tempo']:g} BPM")
        was = d.get("was")
        self.on = tuple(was) if isinstance(was, list) and len(was) == 2 and was[0] in self.packs else None
        self.says = ["Back to before: " + "; ".join(back) + "."]
