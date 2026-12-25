"""Play along: one person plays an instrument, and the picture follows. The engine's side of the card (stage/panel/play_along.js).

    play  op allow   on, agree        the microphone may be used (stage.playsound.Permit): a person's yes, for this session only
          op source  source, port?, device?      none | orba | midi | sound
          op scene   id               a ready scene (stage/play_scenes.json), in a layer of its own, at once with a short fade
          op stop                     take that scene off

Only a person uses it: every op from an AI, the Full show or another automatic driver is refused. Choosing what is played changes no picture;
only `scene` does. What is heard becomes the play.* signals (stage.player). MIDI and the sound input are started when they are chosen and not
before, so neither costs anything unused. Everything here runs on the render thread; opening and listing sound inputs can take seconds and is
done on a worker."""
import json
import math
import struct
import threading

from . import playscenes as _ps
from .midi import identify
from .player import Player
from .playsound import Permit, SoundFollower

MACHINES = frozenset(("agent", "assistant", "mcp", "showpilot", "demopilot", "copilot", "autopilot"))
CRYSTAL = "play_along_crystal"
FADE = dict(kind="fade", beats=2)
WALL_COMES_S = 10.0                    # a wall look comes by dimming, four beats: until then it counts as on
NO_MIDI = "MIDI is not running here (Stage was started with --no-midi, or MIDI support is not installed)."
NO_SOUND = "Sound is not running here (Stage was started with --no-audio)."


def is_instrument(name):
    """An Orba, by the name its port or sound input has."""
    return identify(name).id == "instrument"


class PlayAlong:
    def __init__(self, engine, now):
        self.e, self.now = engine, now
        self.player, self.permit = Player(), Permit(now)
        self.follower = None
        self.start_midi = None               # set by the app when MIDI is not running but may: fn() -> stage.midi.MidiControl
        self.open_sound = None               # set by the app: fn(follower) -> stage.audio_input.AudioInput with nothing chosen
        self.port = None                     # the MIDI port a person chose, or None: every one that is not a known controller
        self._own_midi = None                # the MidiControl started for this alone: closed again when it is not used
        self._input, self._device, self._inputs, self._error = None, "", [], ""
        self._lock, self._job, self._gen = threading.Lock(), None, 0
        self.scenes, self.problems = _ps.load()
        self.scene = None                    # (its id, the cell's uid), or (its id, None) for a wall look
        self._wall = None                    # the wall look that is played: dict(name, set, follow: [(control, Param, spec, DriverRuntime)], until)
        self._look = 0.0

    # ---------------------------------------------------------------- commands
    def command(self, c, source=None):
        if source in MACHINES:
            raise ValueError("Play along is a person's: an assistant or an automatic show cannot use it")
        op = c.get("op")
        fn = getattr(self, "_do_" + op, None) if op in ("allow", "source", "scene", "stop") else None
        if fn is None:
            raise ValueError("play: op must be allow, source, scene or stop")
        fn(c)

    def _do_allow(self, c):
        on = c.get("on")
        if not isinstance(on, bool):
            raise ValueError("play: on must be true or false")
        if not on:
            self._forbid()
            return
        if c.get("agree") is not True:
            raise ValueError("play: the microphone needs a person who agrees (agree: true)")
        if self.open_sound is None:
            raise ValueError(NO_SOUND)
        self.permit.allow()
        self._work(None)

    def _forbid(self):
        self.permit.forbid()
        self._close_sound()
        if self.player.source == "sound":
            self.player.use("none", self.now())

    def _do_source(self, c):
        src, port, device = c.get("source"), c.get("port"), c.get("device")
        if src not in ("none", "orba", "midi", "sound"):
            raise ValueError("play: source must be none, orba, midi or sound")
        for v in (port, device):
            if v is not None and not isinstance(v, str):
                raise ValueError("play: port and device are names")
        if src == "sound":
            self.permit.check()
            if self.open_sound is None:
                raise ValueError(NO_SOUND)
            self._leave_midi()
            self.permit.used()
            if self.follower is None:
                self.follower = SoundFollower(now=self.now)
            self.follower.reset()
            self.player.use("sound", self.now(), self.follower)
            self._work(device or "")
            return
        if src in ("orba", "midi"):
            ctl = self._midi()
            if port and src == "midi" and port not in [p["name"] for p in ctl.input.ports()]:
                raise ValueError(f"there is no MIDI instrument named {port[:60]!r}")
        self._close_sound()
        self.player.use(src, self.now())
        self.port = port if src == "midi" else None
        if src == "none":
            self._leave_midi()
        else:
            ctl.tap, ctl.played = self.player.midi, self.played

    def _midi(self):
        ctl = self.e.midi
        if ctl is None:
            ctl = self.start_midi() if self.start_midi is not None else None
            if ctl is None:
                raise ValueError(NO_MIDI)
            ctl.quiet = True                                 # started for playing: no controller gets a job by itself
            self._own_midi = ctl
        return ctl

    def _leave_midi(self):
        ctl = self.e.midi
        if ctl is None:
            return
        ctl.tap = ctl.played = None
        if ctl is self._own_midi:
            self._own_midi = self.e.midi = None
            threading.Thread(target=ctl.close, name="stage-play-midi-close", daemon=True).start()       # it waits for its thread: not here

    def played(self, name):
        """Is this port the instrument that is played along?"""
        if self.player.source == "orba":
            return is_instrument(name)
        if self.player.source != "midi":
            return False
        return name == self.port if self.port else identify(name).id in ("instrument", "keyboard", "generic")

    # ---------------------------------------------------------------- the sound input
    def _work(self, device):
        """Look for the inputs, and open one unless `device` is None ("" is the usual microphone). On a worker; the newest call wins."""
        with self._lock:
            self._gen += 1
            gen, self._error = self._gen, ""
            if self._input is None:
                if self.follower is None:
                    self.follower = SoundFollower(now=self.now)
                self._input = self.open_sound(self.follower)
                self._input.start()                          # with nothing chosen: no input is opened
        self._job = threading.Thread(target=self._open, args=(gen, device), name="stage-play-sound", daemon=True)
        self._job.start()

    def _open(self, gen, device):
        try:
            rows = [d for d in self._input.devices() if d.get("kind") == "input"]
            rows.sort(key=lambda d: (not is_instrument(d["name"]), not d.get("default")))
            with self._lock:
                self._inputs = [dict(name=d["name"], default=bool(d.get("default")), instrument=is_instrument(d["name"])) for d in rows][:12]
                if device is None or gen != self._gen or not self.permit.on:       # asked again where it is really opened
                    return
                pick = next((d["name"] for d in rows if d["name"] == device), None) if device else \
                    next((d["name"] for d in rows if d.get("default")), rows[0]["name"] if rows else None)
                if pick is None:
                    self._error = "That input is not there any more." if device else \
                        "No microphone was found. Windows Settings, Privacy, Microphone: let desktop apps use it."
                    return
                self._input.select(pick, "input")
                self._device = pick
        except Exception as ex:                              # noqa: BLE001  sound drivers raise all sorts of things
            with self._lock:
                if gen == self._gen:
                    self._error = f"The microphone could not be opened ({type(ex).__name__})."

    def _close_sound(self):
        with self._lock:
            self._gen += 1
            self._device, self._error = "", ""
            if self._input is not None:
                self._input.select("none", "none")

    def busy(self):
        return self._job is not None and self._job.is_alive()

    # ---------------------------------------------------------------- scenes
    def _find(self, sid):
        s = next((s for s in self.scenes if s["id"] == sid), None) if isinstance(sid, str) else None
        if s is None:
            raise ValueError("play: there is no such scene; known: " + ", ".join(s["id"] for s in self.scenes))
        return s

    def resolve(self, c):
        """Any thread, before the command is queued: the clip a scene needs, looked up or made (this reads and writes files)."""
        c = {k: v for k, v in c.items() if not k.startswith("_")}
        if c.get("op") != "scene":
            return c
        try:
            s = self._find(c.get("id"))
            why = _ps.why_not(s, self.e.lean_gate, self._mapped())
            if why:
                raise ValueError(why)
            c["_clip"] = self._clip(s["clip"]) if _ps.wall_name(s["clip"]) is None else {}
        except ValueError as ex:
            c["_why"] = str(ex)
        except Exception as ex:                              # noqa: BLE001
            c["_why"] = f"the scene could not be prepared ({type(ex).__name__})"
        return c

    def _clip(self, clip):
        if clip.startswith("gen:"):
            from .effects import gen_clip
            return gen_clip(clip[4:])
        if clip.startswith("model:"):
            return self._model(clip[6:])
        rows = self.e._get_library().search(tags=(clip[5:],))
        rows = [r for r in (rows[0] if isinstance(rows, tuple) else rows) if not r.missing]
        gate = self.e.lean_gate
        if gate is not None:
            rows = [r for r in rows if gate.classify_clip(r.as_dict() if hasattr(r, "as_dict") else r.slot_clip()).state != "OFF"]
        if not rows:
            raise ValueError(f"It needs a loop with the tag {clip[5:]!r} in the library, and there is none.")
        self.e.request_path(rows[0].id)
        return rows[0].slot_clip()

    def _model(self, name):
        from . import meshes
        folder, gate = self.e.models_dir, self.e.lean_gate
        if name == "any":
            name = self._playing_model()
            info = next((m for m in meshes.list_models(folder) if m["name"] == name), None) if name else None
            if info is None or (gate is not None and gate.classify_model(info).state == "OFF"):
                name = CRYSTAL
        path = meshes.path_of(folder, "model:" + name)
        if name == CRYSTAL and not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(crystal())
            tmp.replace(path)
        if path is None or not path.is_file():
            raise ValueError(f"It needs the 3D model {name!r}, and it is not in the library.")
        return meshes.clip_dict("model:" + name)

    def _playing_model(self):
        """The name of the 3D model on the picture now, or None. One in another layer comes before the scene's own."""
        comp = self.e.comp
        own, found = comp.play_layer(), None
        for li, p in list(self.e.live().get("transport", {}).get("playing", {}).items()):
            cell = p.get("cell")
            slot = comp.slot(cell[0], int(li), cell[1]) if cell else None
            if slot is not None and slot.clip_id.startswith("model:"):
                found = slot.clip_id[6:]
                if int(li) != own:
                    return found
        return found

    def _do_scene(self, c):
        s = self._find(c.get("id"))
        if c.get("_why") or "_clip" not in c:
            raise ValueError(f"{s['name']}: {c.get('_why') or 'not prepared'}")
        e = self.e
        if e.showpilot.on:                                   # the person takes the picture: the Full show would soon put its own clips over it
            e._cmd_showpilot(0, dict(on=False), None)
        if _ps.wall_name(s["clip"]) is not None:
            self._put_wall(s)
            return
        self._wall_off()                                     # else the mapped shapes would go on showing the look, and this scene behind it would not be seen
        d, l, col = e.comp.apply(dict(cmd="play_show", recipe=_ps.recipe(s, c["_clip"], e.lean_gate)))
        text = e.comp.text_layer()
        for li in [int(k) for k in e.transport.state()["playing"]]:
            if li not in (l, text):
                e._cmd_stop_layer(0, dict(layer=li, unit="now", transition=FADE), None)
        e._cmd_launch_cell(0, dict(deck=d, layer=l, column=col, unit="now", transition=FADE), None)
        self.scene = (s["id"], e.comp.slot(d, l, col).uid)

    # ---- a ready-made wall look (stage.mapping.wall_looks) in place of a clip
    def _mapped(self):
        """Are there mapped shapes to draw on?"""
        m = getattr(self.e, "mapping", None)
        return m is not None and bool(m.output(None).set.enabled())

    def _put_wall(self, s):
        from .drivers import DriverRuntime
        name, params = _ps.wall_name(s["clip"]), _ps._params(s["clip"])
        lean = self.e.lean_gate is not None and self.e.lean_gate.profile.active
        parts = [s] if lean else [s, s["rich"]]
        l = self.e.comp.play_layer()
        if l is not None and str(l) in self.e.transport.state()["playing"]:
            self.e._cmd_stop_layer(0, dict(layer=l, unit="now", transition=FADE), None)
        self.e._cmd_wall_look(0, dict(name=name, unit="now"), None)
        self._wall = dict(name=name, until=self.now() + WALL_COMES_S, set={k: v for p in parts for k, v in p["set"].items()},
                          follow=[(k, params[k], spec, DriverRuntime(spec)) for p in parts for k, spec in p["follow"]])
        self.scene = (s["id"], None)

    def on_wall(self, values, dt, signals):
        """The Room look's values of this frame, moved by what is played while the look this scene put on is the one that is on. The show's own controls
        are not touched: as soon as a person changes one, or another look comes, theirs count."""
        w = self._wall
        if w is None or not isinstance(values, dict) or self.e.mapping.room.ready != w["name"]:
            return
        values.update(w["set"])
        for k, p, spec, run in w["follow"]:
            values[k] = p.clean(p.lo + (spec["lo"] + (spec["hi"] - spec["lo"]) * run.step(dt, signals)) * p.span)

    def _wall_off(self):
        """The Room look goes, by dimming; its other controls stay as they are, so whoever switches it on again finds them."""
        self._wall = None
        if self.e.comp.bank.base("room_on") > 0.002:
            self.e.transport.launch_look(dict(room_on=0.0), "now", FADE)

    def _do_stop(self, c):
        if self._wall is not None and self.scene is not None:
            self._wall_off()
            self.scene = None
            return
        l = self.e.comp.play_layer()
        if l is None or str(l) not in self.e.transport.state()["playing"]:
            raise ValueError("play: no scene is playing")
        self.e._cmd_stop_layer(0, dict(layer=l, unit="now", transition=FADE), None)
        self.scene = None

    # ---------------------------------------------------------------- every frame
    def signals(self):
        """The play.* signals of this frame."""
        t = self.now()
        p = self.player
        if p.source == "none" and not self.permit.on:
            return p.step(t)
        n = p.n
        out = p.step(t)
        if self.permit.on:
            if p.source == "sound" and p.n != n:
                self.permit.used()
            if self.permit.over():
                self._forbid()
        if p.source in ("orba", "midi") and t - self._look >= 0.5:
            self._look = t
            if p.notes and not any(r["name"] == p.heard and r["connected"] for r in self._ports()):
                p.release_all(t)                             # it was unplugged with a note held
        return out

    def _ports(self):
        return self.e.midi.input.ports() if self.e.midi is not None else []

    def _words(self, live):
        src = self.player.source
        if src == "none":
            return "Choose what you play."
        if src == "sound":
            if self._error:
                return self._error
            if not self._device:
                return "Opening the microphone..."
            st = self._input.state()
            if not st.get("ok"):
                return f"{self._device}: " + str(st.get("error") or "no sound arrives") + "."
            return "I hear you." if live["hits"] else f"Listening to {self._device}. Play something."
        ctl = self.e.midi
        if ctl is not None and not ctl.input.available and ctl.input.error:
            return ctl.input.error
        names = [p["name"] for p in self._ports() if p["connected"] and self.played(p["name"])]
        if not names:
            return "No Orba found. Plug it in with its USB cable and switch it on; it is found by itself." if src == "orba" else \
                "No MIDI instrument found. Plug it in; it is found by itself."
        return "I hear you." if live["hits"] else f"Connected: {', '.join(names)[:80]}. Play something."

    def packet(self):
        """The live packet's `play`."""
        self._scene_over()
        p = self.player
        live = p.packet(self.now())
        live.update(permit=self.permit.packet(), listening=bool(self._device), device=self._device, port=self.port,
                    scene=self.scene[0] if self.scene else None, words=self._words(live))
        return live

    def _scene_over(self):
        """The button is lit while the scene really is on the picture, or about to be."""
        if self.scene is None:
            return
        if self.scene[1] is None:
            if self._wall is None or self.e.mapping.room.ready != self._wall["name"] and self.now() > self._wall["until"]:
                self.scene = self._wall = None
            return
        hit = self.e.comp.find_slot(self.scene[1])
        st = self.e.transport.state()
        if hit is None or not (st["playing"].get(str(hit[1]), {}).get("cell") == [hit[0], hit[2]] or st["pending_all"]):
            self.scene = None

    def api(self):
        """Any thread: GET /api/play, what the card offers."""
        gate, mapped = self.e.lean_gate, self._mapped()
        rows = []
        for s in self.scenes:
            why = _ps.why_not(s, gate, mapped)
            rows.append(dict(id=s["id"], name=s["name"], words=s["words"], ready=not why, why=why))
        return dict(scenes=rows, problems=self.problems, inputs=list(self._inputs), midi=self.e.midi is not None or self.start_midi is not None,
                    sound=self.open_sound is not None,
                    ports=[dict(name=p["name"], instrument=is_instrument(p["name"])) for p in self._ports() if p["connected"]])

    def close(self):
        self._forbid()
        if self._input is not None:
            self._input.stop()
        self.player.use("none", 0.0)


def crystal():
    """The .glb that comes with it: a cut stone of 320 facets, each a piece that can fly away. Made from numbers, no artist and no licence."""
    g = (1 + math.sqrt(5)) / 2
    v = [(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]

    def unit(p):
        n = math.sqrt(sum(x * x for x in p))
        return tuple(x / n for x in p)
    tris = [tuple(unit(v[i]) for i in t) for t in f]
    for _ in range(2):
        tris = [q for a, b, c in tris for ab, bc, ca in [(unit([(x + y) / 2 for x, y in zip(a, b)]), unit([(x + y) / 2 for x, y in zip(b, c)]),
                                                         unit([(x + y) / 2 for x, y in zip(c, a)]))]
                for q in ((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca))]
    cut = lambda p: tuple(x * s * (1.0 + 0.10 * math.cos(5 * p[0]) * math.cos(4 * p[1]) * math.cos(5 * p[2])) for x, s in zip(p, (0.8, 1.15, 0.8)))      # noqa: E731
    pos, nrm = [], []
    for t in tris:
        a, b, c = (cut(p) for p in t)
        u, w = [y - x for x, y in zip(a, b)], [y - x for x, y in zip(a, c)]
        n = unit((u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]))
        pos += [a, b, c]
        nrm += [n, n, n]
    raw = [struct.pack(f"<{3 * len(x)}f", *(k for p in x for k in p)) for x in (pos, nrm)]
    js = dict(asset=dict(version="2.0", generator="EntheoLoom Play along"), buffers=[dict(byteLength=sum(map(len, raw)))],
              bufferViews=[dict(buffer=0, byteOffset=i * len(raw[0]), byteLength=len(raw[i])) for i in (0, 1)],
              accessors=[dict(bufferView=i, componentType=5126, count=len(pos), type="VEC3", min=[min(p[k] for p in x) for k in range(3)],
                              max=[max(p[k] for p in x) for k in range(3)]) for i, x in enumerate((pos, nrm))],
              materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[0.55, 0.75, 1.0, 1.0]))],
              meshes=[dict(primitives=[dict(attributes=dict(POSITION=0, NORMAL=1), material=0)])], nodes=[dict(mesh=0)], scenes=[dict(nodes=[0])], scene=0)
    head = json.dumps(js).encode()
    head += b" " * (-len(head) % 4)
    body = struct.pack("<II", len(head), 0x4E4F534A) + head + struct.pack("<II", len(raw[0]) * 2, 0x004E4942) + raw[0] + raw[1]
    return struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body
