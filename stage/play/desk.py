"""The Figures tab's side of the program: the scene somebody is working on, the room it plays in, what an AI suggests, and the way to the wall.

    Desk(engine)
        command(c, who)      {"cmd": "figures", "op": ...} (render thread). ValueError with the reason when it is refused
        frame(st, dt, sig)   once a frame, before the transport: the room, the events, and the working scene while somebody looks at it
        room()               (things, space, whether real surfaces are mapped)
        show                 what the tab's picture shows now (stage.play.draw.Show), or None
        api(rev)             everything the tab, the assistant and MCP agents read; packet(): the few numbers of every live message

ops     set {scene, base?}   new {}   ready {name}   load {name}   open {deck, layer, column}: the scene to work on      undo, redo
        wall {unit?}: put it on the wall, or bring what is there up to date     off: take it off      keep {deck, layer, column}: into that cell
        say {text}: rules from plain sentences (stage.play.words)      change {rule, text}: one rule said anew, rule its number from 1      drop {rule}
        save {name}, forget {name}: scenes of one's own      fire {rule, where?: preview|wall}, key {key}      room {which: auto|test}
        suggest {scene, why?, base?}, accept {n}, decline {n}, allow {on}

THE WORKING SCENE is one for the whole Stage and is kept in <state>/figures.json with its undo steps' newest state, so nothing is lost.

WHO MAY DO WHAT. A person does everything. What an AI sends with `say`, `change`, `drop`, `set` or `suggest` becomes a suggestion: the person sees the same sentences and takes it or not. Only when the person has
switched `allow` on does an AI's `set` go into the working scene, and then never within CALM seconds of a person's own change, nor on top of a scene it has not read (`base`). An AI never
puts anything on the wall from here: that is GO's matter (stage_go), like for every clip."""
import copy
import json
import time
import zlib

from . import acts, figures, moments, scene as Sc, testroom, words
from .engine import Player
from .draw import Show

CLIP_ID, GEN, LAYER_NAME = "gen:room_scene", "room_scene", "Figures"
UNDO, OWN, IDEAS, CALM, WATCHED = 60, 200, 4, 8.0, 6.0
AI_OPS = ("set", "suggest", "say", "change", "drop")
AI = ("assistant", "agent", "mcp")


def clean_slot(v, slot=None):
    """The slot option `figures`: a scene, for a cell with the generator `room_scene`."""
    if v is None:
        return None
    if slot is not None and getattr(slot, "clip_id", None) != CLIP_ID:
        raise ValueError("figures: only a figures cell takes a scene (put the generator \"room_scene\" there first)")
    return Sc.clean(v)


def _short(ring, W, H, most=36):
    step = max(1, len(ring) // most)
    return [[round(float(x) / W, 4), round(float(y) / H, 4)] for x, y in ring[::step]]


class Desk:
    def __init__(self, engine, path):
        self.e, self.path = engine, path
        self.scene, self.own = Sc.clean(copy.deepcopy(Sc.READY["peekaboo"])), {}
        self.back, self.forth, self.gesture = [], [], None
        self.ideas, self.idea_n, self.allow, self.rev, self.touched = [], 0, False, 1, -1e9
        self.cell, self.which, self.show, self.events, self.next = None, "auto", None, [], []
        self.last, self.watched_at, self.ran, self.tag = None, -1e9, [], ""
        self._test = self._plain = self._drawn = self._real = None
        self._text, self.text = (None, ""), ("", "{}")
        self._load()
        self.player = Player(self.scene, live=True)

    # ------------------------------------------------------------------ the file
    def _load(self):
        try:
            raw = json.loads(self.path.read_text("utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        for k, v in list((raw.get("own") or {}).items())[:OWN] if isinstance(raw.get("own"), dict) else ():
            try:
                self.own[Sc.words_of_name(k, "a name")] = Sc.clean(v)
            except ValueError:
                pass
        try:
            self.scene = Sc.clean(raw["scene"])
        except (ValueError, KeyError):
            pass

    def _save(self):
        text = json.dumps(dict(scene=self.scene, own=self.own))
        path = self.path

        def job():
            path.parent.mkdir(parents=True, exist_ok=True)
            new = path.with_suffix(".tmp")
            new.write_text(text, "utf-8")
            for k in range(8):                                         # somebody may be reading it just now (Windows then refuses)
                try:
                    return new.replace(path)
                except PermissionError:
                    time.sleep(0.05 * (k + 1))
            new.replace(path)
        self.e._post_job(job)

    # ------------------------------------------------------------------ commands
    def command(self, c, who=None):
        op, ai = c.get("op"), (who[0] if who else None) in AI
        fn = getattr(self, "_op_" + op, None) if isinstance(op, str) and op.isidentifier() else None
        if fn is None:
            raise ValueError("figures: op is one of " + ", ".join(n[4:] for n in dir(self) if n.startswith("_op_")))
        if ai and op not in AI_OPS:
            raise ValueError(f"figures: an AI can suggest scenes ({', '.join(AI_OPS)}); this is for a person")
        if ai:
            return self._from_ai(c)
        self.touched = time.monotonic()
        if isinstance(c.get("tag"), str):                              # the tab knows by it which of its changes this state has seen
            self.tag = c["tag"][:40]
        try:
            fn(c)
        except ValueError:
            self.rev += 1                                              # refused: whoever thought it was done looks again
            raise

    def _from_ai(self, c):
        scene = self._said(c) if c["op"] in ("say", "change", "drop") else Sc.clean(c.get("scene"))
        if c["op"] != "suggest" and self.allow and c.get("base") == self.rev and time.monotonic() - self.touched > CALM:
            return self._put(scene, None)
        self._suggest(scene, c.get("why"))

    def _said(self, c):
        """The scene that sentences ask for: say adds rules, change says one anew, drop takes one away."""
        op, s = c["op"], self.scene
        if op != "say":
            n = c.get("rule")
            at = next((i for i, r in enumerate(s["rules"]) if n in (i + 1, r["id"]) and not isinstance(n, bool)), None)
            if at is None:
                raise ValueError(f"figures: rule is a rule's number, 1 to {len(s['rules'])}" if s["rules"] else "figures: this scene has no rules yet")
            old = s["rules"][at]["id"]
            if op == "drop":
                rest = [r for i, r in enumerate(s["rules"]) if i != at]
                return Sc.clean(dict(s, rules=[dict(r, when=dict(on="bars", every=4)) if r["when"].get("rule") == old else r for r in rest]))
        room, _, _ = self._tab_room()
        new = words.say(c.get("text"), s, [t.name for t in room.all if t.name] if room is not None else [], [m["name"] for m in getattr(self.e, "list_models", list)()])
        if op == "change":
            said = new["rules"][len(s["rules"]):]
            if len(said) != 1:
                raise ValueError("figures: change takes one sentence")
            rules = [dict(said[0], id=old) if i == at else r for i, r in enumerate(s["rules"])]
            used = {r["who"] for r in rules} | {f["id"] for f in s["figures"]}
            new = Sc.clean(dict(new, figures=[f for f in new["figures"] if f["id"] in used], rules=rules))
        return new

    def _op_say(self, c):
        self._put(self._said(c), None)

    _op_change = _op_drop = _op_say

    def _op_suggest(self, c):
        self._suggest(Sc.clean(c.get("scene")), c.get("why"))

    def _suggest(self, scene, why):
        why = " ".join(why.split())[:160] if isinstance(why, str) else ""
        self.idea_n += 1
        self.ideas = ([i for i in self.ideas if i["scene"] != scene] + [dict(n=self.idea_n, scene=scene, why=why)])[-IDEAS:]
        self.rev += 1

    def _idea(self, c):
        got = next((i for i in self.ideas if i["n"] == c.get("n")), None)
        if got is None:
            raise ValueError("figures: that suggestion is not there any more")
        self.ideas.remove(got)
        self.rev += 1
        return got

    def _op_accept(self, c):
        self._put(self._idea(c)["scene"], None)

    def _op_decline(self, c):
        self._idea(c)

    def _op_allow(self, c):
        if not isinstance(c.get("on"), bool):
            raise ValueError("figures: allow needs on, true or false")
        self.allow = c["on"]
        self.rev += 1

    def _put(self, scene, gesture, cell=None):
        """The working scene is another one now. One undo step; a run with the same gesture is one."""
        if scene != self.scene:
            if gesture is None or gesture != self.gesture:
                self.back = (self.back + [(self.scene, self.cell)])[-UNDO:]
            self.forth, self.gesture = [], gesture
            self.scene = scene
            self.player.load(scene)
        self.cell = cell if cell is not None else self.cell
        self.rev += 1
        self._save()

    def _op_set(self, c):
        scene = Sc.clean(c.get("scene"))
        if c.get("base") is not None and c["base"] != self.rev:
            raise ValueError("figures: the scene was changed meanwhile; look at it again")
        g = c.get("g")
        self._put(scene, g if isinstance(g, (str, int)) else None)

    def _fresh(self, scene):
        self._put(scene, None)
        self.cell = None                                               # it goes to a cell of its own

    def _op_new(self, c):
        self._fresh(Sc.clean(dict(name="New scene")))

    def _op_ready(self, c):
        s = Sc.READY.get(c.get("name")) if isinstance(c.get("name"), str) else None
        if s is None:
            raise ValueError("figures: ready is one of " + ", ".join(Sc.READY))
        self._fresh(Sc.clean(copy.deepcopy(s)))

    def _op_load(self, c):
        s = self.own.get(c.get("name")) if isinstance(c.get("name"), str) else None
        if s is None:
            raise ValueError("figures: there is no saved scene with that name")
        self._fresh(copy.deepcopy(s))

    def _op_save(self, c):
        name = Sc.words_of_name(c.get("name", self.scene["name"]), "a scene's name")
        if name not in self.own and len(self.own) >= OWN:
            raise ValueError(f"figures: at most {OWN} saved scenes")
        self.scene = dict(self.scene, name=name)
        self.own[name] = copy.deepcopy(self.scene)
        self.rev += 1
        self._save()

    def _op_forget(self, c):
        if self.own.pop(c.get("name") if isinstance(c.get("name"), str) else None, None) is None:
            raise ValueError("figures: there is no saved scene with that name")
        self.rev += 1
        self._save()

    def _step(self, frm, to, what):
        if not frm:
            raise ValueError(f"figures: nothing to {what}")
        to.append((self.scene, self.cell))
        self.scene, self.cell = frm.pop()
        self.gesture = None
        self.player.load(self.scene)
        self.rev += 1
        self._save()

    def _op_undo(self, c):
        self._step(self.back, self.forth, "undo")

    def _op_redo(self, c):
        self._step(self.forth, self.back, "redo")

    def _slot(self):
        """The cell this scene came from or went to, while it still is a figures cell: ((deck, layer, column), slot)."""
        hit = self.e.comp.find_slot(self.cell) if self.cell is not None else None
        if hit is None or hit[3].clip_id != CLIP_ID:
            return None, None
        return tuple(hit[:3]), hit[3]

    def _op_open(self, c):
        dk, l, k = self.e.comp._cell(c)
        s = dk.slots.get((l, k))
        if s is None or s.clip_id != CLIP_ID:
            raise ValueError("figures: that cell holds no scene")
        self._put(copy.deepcopy(s.figures) if s.figures else Sc.clean(dict(name="New scene")), None, s.uid)

    def _op_keep(self, c):
        dk, l, k = self.e.comp._cell(c)
        d, s = c["deck"], dk.slots.get((l, k))
        at = dict(deck=d, layer=l, column=k)
        if s is None or s.clip_id != CLIP_ID:
            if s is not None and c.get("replace") is not True:
                raise ValueError(f"figures: that cell holds {s.name}; choose an empty one, or say replace")
            self.e.comp.apply(dict(cmd="slot_figures", scene=self.scene, **at))
        else:
            self.e.comp.apply(dict(cmd="slot_opts", figures=self.scene, name=self.scene["name"], **at))
        self.cell = self.e.comp.slot(d, l, k).uid
        self.rev += 1

    def _op_wall(self, c):
        at, s = self._slot()
        if s is None:
            at = self.e.comp.apply(dict(cmd="slot_figures", scene=self.scene))
            self.cell = self.e.comp.slot(*at).uid
        elif s.figures != self.scene:
            self.e.comp.apply(dict(zip(("deck", "layer", "column"), at), cmd="slot_opts", figures=self.scene, name=self.scene["name"]))
        self.rev += 1
        if not self.on_wall():
            go = dict(cmd="launch_cell", **dict(zip(("deck", "layer", "column"), at)))
            if c.get("unit") is not None:
                go["unit"] = c["unit"]
            self.e._cmd_launch_cell(0, go, None)

    def playing(self):
        """[(layer, slot)] of every scene that plays now, whether the tab shows it or another."""
        t = self.e.transport
        out = []
        for i, layer in enumerate(self.e.comp.layers):
            st = t._layers.get(layer.uid)
            s = t._slot(st.cur, i) if st is not None and st.cur is not None else None
            if s is not None and s.clip_id == CLIP_ID:
                out.append((i, s))
        return out

    def on_wall(self):
        s = self._slot()[1]
        return s is not None and any(p is s for _, p in self.playing())

    def waiting(self):
        """A scene was launched and waits for its line."""
        t = self.e.transport
        at = {layer.uid: i for i, layer in enumerate(self.e.comp.layers)}
        slots = [t._slot(cell, at[u]) for p in t._pending for u, cell in p["cells"].items() if cell is not None and u in at]
        return any(s is not None and s.clip_id == CLIP_ID for s in slots)

    def _op_off(self, c):
        on = self.playing()
        if not on:
            raise ValueError("figures: no scene is on the wall")
        for i, _ in on:
            self.e._cmd_stop_layer(0, dict(cmd="stop_layer", layer=i), None)

    def _op_fire(self, c):
        ids = [r["id"] for r in self.scene["rules"]]
        if c.get("rule") not in ids:
            raise ValueError("figures: rule is one of " + (", ".join(ids) or "none yet"))
        (self.next if c.get("where") == "wall" else self.events).append(("told", c["rule"]))

    def _op_key(self, c):
        k = c.get("key")
        if not isinstance(k, str) or len(k) != 1 or k not in "0123456789":
            raise ValueError("figures: key is a digit")
        self.event("key", k)

    def _op_room(self, c):
        if c.get("which") not in ("auto", "test"):
            raise ValueError("figures: which is auto or test")
        self.which = c["which"]
        self.rev += 1

    # ------------------------------------------------------------------ every frame
    def event(self, *what):
        """Something happened that rules may wait for: ("key", "3"), ("gesture", name, side). For the wall and for the tab."""
        self.next.append(tuple(what))
        self.events.append(tuple(what))

    def watch(self):
        self.watched_at = time.monotonic()

    def _flat(self, which):
        """The made-up rooms: worked out beside the show the first time."""
        from ..mapping import blocks, facing
        from .room import Rooms
        if which == "test":
            if self._test is None:
                self._test = (Rooms(), testroom.sset(), facing.Space(blocks.flat(testroom.SIZE)))
            f, sset, space = self._test
        else:
            if self._plain is None:
                self._plain = (Rooms(), testroom.sset(only=("none",)), facing.Space(blocks.flat(testroom.SIZE)))
            f, sset, space = self._plain
        return f.want(sset), space, False

    def room(self):
        """The room the wall has: the mapped things, or one plain wall."""
        o = self.e.mapping.output()
        if not o.set.enabled():
            return self._flat("plain")
        r = self.e.mapping.room
        if self._real is None:
            from .room import Rooms
            self._real = Rooms()
        return self._real.want(o.set), r.space(tuple(o.set.output)), True

    def _tab_room(self):
        real = self.which == "auto" and bool(self.e.mapping.output().set.enabled())
        return self.room() if real else self._flat("test")

    def frame(self, st, dt, sig):
        t = self.e.transport
        t.figures_room, t.figures_events, self.next = self.room, tuple(self.next), []
        if time.monotonic() - self.watched_at > WATCHED:
            self.show, self.events = None, []
            return
        things, space, _ = self._tab_room()
        f = self.player.frame(st.beat, dt, sig, things, tuple(self.events), st.beats_per_bar, st.phrase_beats, space=space)
        self.events = []
        self.ran = (self.ran + list(f.ran))[-8:]
        self.show = Show(f.figures, f.marks, things, space, f.troupes) if things is not None else None

    # ------------------------------------------------------------------ what others read
    def packet(self):
        out = dict(rev=self.rev, text=self.text[0], waiting=self.waiting(), wall=self.on_wall(), ideas=len(self.ideas))
        if self.show is not None:
            out["now"] = self.player.state()
            if self.player.cannot():
                out["cannot"] = self.player.cannot()
        if self.touched > 0 or out["wall"]:                             # somebody uses it: helpers may know what it says
            out["lines"] = [x[:140] for x in self.lines()[:8]]
        return out

    def lines(self):
        """The working scene in words, for AI helpers."""
        return [f"{i}. {Sc.text(self.scene, r)}" + (" (off)" if r.get("off") else "") for i, r in enumerate(self.scene["rules"], 1)]

    def said(self, scene):
        return [dict(id=r["id"], words=[list(w) for w in Sc.sentence(scene, r)]) for r in scene["rules"]]

    def _slow(self):
        fps, want = getattr(self.e, "_fps", 0.0), self.e.target_fps or 60.0
        return bool(getattr(self.e, "lean_active", False)) or 5.0 < fps < 0.8 * want

    def heavy(self, spec):
        """Why a figure is much for this computer, or "": shown on its card."""
        if spec.cost < 3 or not self._slow():
            return ""
        return "a light computer: this one may slow the picture down" if getattr(self.e, "lean_active", False) else "the picture is slower than it should be already; this one costs more"

    def catalogue(self):
        return dict(
            figures=[dict(kind=k, label=f.label, says=f.says, looks=list(f.looks), hue=f.hue, model=f.model, heavy=self.heavy(f), acts=list(acts.of(k))) for k, f in figures.ALL.items()],
            acts={k: dict(label=a.label, words=a.words, target=a.target, likes=list(a.likes), beats=a.beats, touches=bool(a.touches), group=a.group) for k, a in acts.ALL.items()},
            when=list(moments.ALL), kinds=Sc.KIND_WORDS, picks=list(Sc.PICKS), answers=Sc.ANSWER_WORDS,
            ready={k: dict(name=s["name"], rules=len(s["rules"]), figures=[f["kind"] for f in s["figures"]]) for k, s in Sc.READY.items()},
            most=dict(figures=Sc.MOST_FIGURES, rules=Sc.MOST_RULES))

    def things(self):
        """The room as the tab draws it, 0..1, y down."""
        t, _, real = self._tab_room()
        if t is None:
            return None
        rev = (real, self.e.mapping.output().set.rev)
        if self._drawn is None or self._drawn[0] is not t or self._drawn[1] != rev:
            self._drawn = (t, rev, self._outlines(t, real))
        return self._drawn[2]

    def _outlines(self, t, real):
        W, H = t.output
        about = {s["id"]: s for s in self.e.mapping.output().set.surfaces} if real else {}
        one = lambda x: dict(n=x.n, id=x.id, name=x.name, kind=x.kind, rings=[_short(r, W, H) for r in x.rings], at=[round(x.centre[0] / W, 4), round(x.centre[1] / H, 4)], order=x.order,
                             named=not real or not str((about.get(x.id) or {}).get("name", "")).lower().startswith(("surface", "scan", "thing")))
        return dict(real=real, mapped=bool(self.e.mapping.output().set.enabled()), size=[W, H], things=[one(x) for x in sorted(t.all, key=lambda x: (x.hides, x.order))])

    def publish(self):
        """Render thread, after the frame: (revision, JSON) for other threads to read, while somebody reads it."""
        if time.monotonic() - self.watched_at < 10.0:
            d = self.api()
            if self.last is not d:
                self.last, text = d, json.dumps(d)
                self.text = (f"{zlib.crc32(text.encode()):08x}", text)

    def api(self):
        room = self.things()
        on = [s.name for _, s in self.playing()]
        key = (self.rev, self.on_wall(), tuple(on), self.waiting(), self.which, id(room), self._slow())
        if self._text[0] != key:
            at, _ = self._slot()
            self._text = (key, dict(rev=self.rev, tag=self.tag, playing=on, waiting=self.waiting(), scene=self.scene, words=self.said(self.scene), undo=len(self.back), redo=len(self.forth), allow=self.allow, cell=list(at) if at else None, wall=self.on_wall(), same=self._slot()[1] is not None and self._slot()[1].figures == self.scene,
                                    own=sorted(self.own), ideas=[dict(n=i["n"], why=i["why"], scene=i["scene"], words=self.said(i["scene"])) for i in self.ideas], room=room, which=self.which,
                                    catalogue=self.catalogue()))
        return self._text[1]
