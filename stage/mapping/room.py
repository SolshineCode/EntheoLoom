"""Room looks: light that Stage draws by itself on the mapped surfaces, made from the mapping's own shapes.

`lines`: bands of colour that flow round the outlines of the things in the picture. `eyes`: eyes that open wherever one fits, whole and upright,
between them threads of light, and all of them watch the same moving point. Others join in LOOKS, KINDS and a branch of GLSL; they share the
controls below and the choice each surface has:

    surface["look"]    auto (the default)   walls show the room look (`room_kind`), things that lie on them keep the show's film, or show
                                            a look of their own with `room_things`
                       film                 always the show
                       lines, eyes, blocks  that look instead of the show
                       both                 the show, with lines round the outlines
                       run, veins, scales, stripes, contours, fill      looks made for the inside of a thing (stage.mapping.ways)
                       each                 another one of these on every leaf, the film and an eye among them
                       lamp, waves, crystals     looks on the true form of whatever stands there: trunks, bushes, rocks (stage.mapping.forms)

The controls belong to the show (comp/room_...: saved, undone, on MIDI, followed by sound sources like any other); the choice per surface
belongs to the mapping. With `room_on` at 0, its default, nothing of this is computed, compiled or drawn.

It is drawn after the show's picture, so what guards that picture is applied here again: master and blackout (level), freeze (the clock
stands still) and, while the flash limiter is on, a ceiling on how fast any spot may change. `State` is the one place for that."""
import math
import time

from . import illusion_room as _ill
from . import handplay as _play, looptime as _time, mudras as _mudras, neon as _neon

LOOKS = ("auto", "film", "lines", "eyes", "blocks", "neon", "both", "run", "veins", "scales", "stripes", "contours", "fill", "each", "lamp", "waves", "crystals", "depth", "shadows", "sanctuary", "lamps")
INSIDE = dict(run=4, veins=5, scales=6, stripes=7, contours=9, fill=11, each=12)      # the shader's numbers; 8 the film and 10 an eye, in `each`
KINDS = ("lines", "eyes", "blocks", "lamp", "waves", "crystals", "neon", "depth", "shadows", "sanctuary", "lamps")
BLOCKS = 13                    # the shader's number for the living wall (stage.mapping.blocks)
FORMS = dict(lamp=14, waves=15, crystals=16)      # and for the looks on the measured form of trunks, bushes, rocks (stage.mapping.forms)
DEPTH_KIND, DEPTH = 7, 18       # neon that knows depth (stage.mapping.depthneon): its room_kind and the shader's number
MOST_EYES = 28                 # on one surface
EYE_WIDE = 3.4                 # the widest eye, in `room_size`

#        name        lo   hi   default  label              meaning
CONTROLS = (
    ("room_on",       0.0, 1.0, 0.0, "Room look", "fades the look that flows round the mapped shapes in (1) and out (0)"),
    ("room_kind",     0.0, 10.0, 0.0, "Lines, eyes or blocks", "0 flowing lines, 1 eyes, 2 the wall as blocks that push out; on trunks, bushes and rocks: 3 a wandering lamp, 4 waves, 5 crystals, 6 neon contours; in a measured room: 7 neon that knows how far away everything is, 8 the plants' shadows are light and wander, 9 a sanctuary behind the cloth, 10 two lamps wander"),
    ("room_strength", 0.0, 2.0, 1.0, "Brightness", "how bright it is"),
    ("room_speed",   -1.0, 1.0, 0.24, "Speed", "bands a second that pass a spot; below 0 they flow towards the outlines"),
    ("room_size",    10.0, 300.0, 57.0, "Spacing", "projector pixels from band to band; an eye is up to 3.4 times as wide"),
    ("room_width",    0.05, 1.0, 0.42, "Line width", "share of the spacing a band takes"),
    ("room_fine",     0.0, 1.0, 0.65, "Fine lines", "thin lines between the bands"),
    ("room_wave",     0.0, 1.0, 0.5, "Waviness", "how far the bands leave the exact shape of the outlines"),
    ("room_hue",      0.0, 1.0, 0.0, "Colour", "where in the rainbow the colours begin"),
    ("room_range",    0.0, 1.0, 0.6, "Colour range", "0 one colour, 1 the whole rainbow"),
    ("room_film",     0.0, 1.0, 0.0, "Colours from the film", "0 its own colours, 1 those of the show's picture at that spot"),
    ("room_edge",     0.0, 1.0, 0.7, "Edge glow", "light along the outlines themselves"),
    ("room_music",    0.0, 1.0, 0.3, "Follow the music", "how much louder music makes it brighter and wider"),
    ("room_from",     0.0, 1.0, 0.5, "Flow from", "0 only the things, 0.5 every outline, 1 only the borders of the walls"),
    ("room_count",    1.0, 28.0, 24.0, "How many eyes", "at most, on each surface"),
    ("room_blink",    0.0, 1.0, 0.4, "Blinking", "how often the eyes blink; 0 never"),
    ("room_watch",    0.0, 1.0, 0.0, "What they watch", "0 a wandering point, 0.5 a point that jumps with the music, 1 the point set by the next two"),
    ("room_x",        0.0, 1.0, 0.5, "Watch left to right", "where the eyes look across the picture"),
    ("room_y",        0.0, 1.0, 0.5, "Watch bottom to top", "where the eyes look up the picture"),
    ("room_things",   0.0, 1.0, 0.0, "Looks on the things", "0 things keep the film, 1 every leaf and object gets a look of its own"),
    ("room_tint",     0.0, 1.0, 0.67, "Colour of the things", "where in the rainbow their looks begin; 0.67 the yellow-green that real leaves throw back best"),
    ("room_walls",    0.0, 1.0, 0.3, "Walls beside the things", "how bright the walls stay while the things have looks: leaves and cloth throw back far less light"),
    ("room_block",    0.015, 0.15, 0.024, "Block size", "a block's width, in distances to the back wall"),
    ("room_depth",    0.0, 0.3, 0.09, "How far they push", "in distances to the back wall. Small holds for everybody in the room; large is right from one place only"),
    ("room_gap",      0.0, 0.4, 0.09, "Gaps", "the dark joint between blocks, as a share of a block"),
    ("room_metal",    0.0, 1.0, 0.0, "Stone or metal", "0 rough stone, 1 brushed metal"),
    ("room_light_x", -1.0, 1.0, 0.8, "Lamp left or right", "where the first lamp stands beside the wall; the second stands across from it"),
    ("room_light_y", -1.0, 1.0, 0.55, "Lamp low or high", "how high the first lamp stands"),
    ("room_light2",   0.0, 1.0, 0.4, "Second lamp", "the light from the other side"),
    ("room_shape",    0.0, 3.0, 0.0, "What pushes them", "0 ripples alone, 1 an eye, 2 a 3D model, 3 the show's picture"),
    ("room_big",      0.1, 1.2, 0.34, "Size of the shape", "half its width as the viewer sees it; 1 is a very wide view"),
    ("room_stand",    0.0, 1.0, 0.5, "Dark round the shape", "0 the same stone everywhere, 1 the blocks round the shape go dark"),
    ("room_colours",  0.0, 1.0, 0.0, "Model colours", "0 plain stone like the wall, 1 like pixel art"),
    ("room_px",      -1.0, 1.0, 0.2, "Shape left or right", "where the shape is"),
    ("room_py",      -1.0, 1.0, 0.0, "Shape low or high", "where the shape is"),
    ("room_turn",    -1.0, 1.0, 0.45, "Turning", "how fast a 3D model turns: up to half it swings to and fro, beyond that it goes round"),
    ("room_rise_s",   0.5, 30.0, 6.0, "Rise time", "seconds a rise takes to come up, and to sink again"),
    ("room_rise_hold", 0.0, 60.0, 4.0, "Rise stays", "seconds the shape stays out in a rise"),
    ("room_rise_again", 0.0, 1.0, 0.0, "Rise again", "0 a rise happens once, 1 again and again"),
    ("room_ripple",   0.0, 1.0, 0.35, "Ripples", "waves that run through the blocks all the time"),
    ("room_seen",     0.0, 1.0, 0.0, "Seen from", "0 the projector's place, 1 the chosen place, 0.5 halfway between"),
    ("room_vx",      -1.5, 1.5, 0.0, "Place to the right", "of the projector's lens, in distances to the back wall; below 0 to its left"),
    ("room_vy",      -1.5, 1.5, 0.0, "Place above", "the projector's lens; below 0 under it"),
    ("room_vz",      -2.0, 0.9, 0.0, "Place in front", "of the projector's lens, towards the wall; below 0 behind it"),
    ("room_sway",     0.0, 1.0, 0.5, "The view sways", "how far the look into the sanctuary moves by itself, so that near and far part"),
    ("room_plants",   0.0, 1.0, 0.8, "Light in the plants", "light that runs up through stems and veins of the real plants beside the sanctuary"),
    ("room_cloth_light", 0.0, 4.0, 0.0, "Extra light on the cloth", "while the look is shown, for a dark cloth; below 1 the cloth keeps its own"),
    ("room_rest_light", 0.0, 4.0, 0.0, "Extra light elsewhere", "while the look is shown, for every surface that is no cloth; below 1 each keeps its own"),
    ("room_mix",      0.0, 1.0, 1.0, "Over the show", "0 the show shines through, 1 the look alone where it is shown"),
    ("room_near",     0.0, 2.0, 0.8, "Near things", "neon in depth: how bright what is nearest to the projector is"),
    ("room_far",      0.0, 2.0, 1.0, "Far things", "neon in depth: how bright the back is, cloth and wall"),
    ("room_pass",     0.0, 1.0, 0.6, "Wave of light", "neon in depth: how strong the light is that travels from near to far"),
    ("room_pass_bars", 1.0, 32.0, 4.0, "Bars a wave", "neon in depth: how many bars the wave takes from the nearest to the farthest"),
) + _neon.CONTROLS + _play.CONTROLS
NAMES = tuple(c[0] for c in CONTROLS)
DEFAULTS = {c[0]: c[3] for c in CONTROLS}
PLACE = ("room_seen", "room_vx", "room_vy", "room_vz")           # belongs to the room and its people, not to a look
CALM_HZ = 2.0                  # with the flash limiter on no spot passes more bands than this a second, fine lines included
FINE = 3                       # fine lines to a band
RISE_S, FALL_S, CALM_S = 0.15, 0.6, 1.2


def clean_look(raw):
    """A Room look as a value, for a column or `room_go`: {room_...: number, "model": name, "ready": a ready-made one (stage.mapping.wall_looks)}. Only what it names is changed. None stays None."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or not raw:
        raise ValueError("a room look must name at least one control, like {\"room_on\": 1, \"room_kind\": 1}")
    span, out = {c[0]: c[1:3] for c in CONTROLS}, {}
    for k, v in raw.items():
        if k == "ready":
            from .wall_looks import check
            try:
                out[k] = check(v)
            except ValueError as ex:
                raise ValueError(f"'ready': {ex}") from None
            continue
        if k == "model":
            if not isinstance(v, str) or len(v) > 64 or any(ch not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for ch in v):
                raise ValueError("'model' must be the name of a 3D model in the library's models folder, or empty")
            out[k] = v
            continue
        if k not in span or k in PLACE:
            raise ValueError(f"a room look cannot hold {str(k)[:32]!r}")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{k} must be a number")
        out[k] = min(max(float(v), span[k][0]), span[k][1])
    return out


def shown(surface, kind, room_kind=0.0, things=0.0):
    """1 lines, 2 lines round the show, 3 eyes, 4 and more a look for insides, 0 the show alone, for a surface that is a "wall" or a "thing"."""
    look = surface.get("look", "auto")
    if look == "auto":
        if surface["content"] != "main":
            return 0
        k = int(room_kind + 0.5)
        if k == _neon.KIND:
            return _neon.LOOK                                          # every part of the set is drawn, things too
        if k == DEPTH_KIND:
            return DEPTH
        if k > 2:                                                     # the form knows by itself where something is
            return FORMS.get(KINDS[k]) or _ill.LOOKS.get(KINDS[k], 0)
        return (1, 3, BLOCKS)[k] if kind == "wall" else (3 if k == 1 else INSIDE["each"]) if things > 0.5 else 0
    return INSIDE.get(look) or FORMS.get(look) or _ill.LOOKS.get(look) or dict(film=0, lines=1, both=2, eyes=3, blocks=BLOCKS, neon=_neon.LOOK, depth=DEPTH)[look]


class State:
    """What every window draws this frame, set once a frame by the engine. One clock, so that several projectors agree."""
    leads = True                                                      # the show's own; a cell's (room_cells.Cell) follows it

    def __init__(self):
        self.values = dict(DEFAULTS)
        self.level = 1.0                                              # master, and 0 in a blackout
        self.phase, self.t, self.loud = 0.0, 0.0, 0.0
        self.watch, self._goal, self._hit, self._since = [0.5, 0.5], [0.5, 0.5], 0.0, 9.0      # where the eyes look, 0..1 of the picture, y up
        self.dt, self.beat, self._beat = 0.0, dict(bass=0.0, level=0.0, rings=[(9.0, 0.0)] * 4), None      # for the living wall
        self.model, self.room_file, self._geometry = "", None, {}      # the 3D model that pushes it; the measured room (room.json), if there is one
        self.sweeps, self._space, self._look_again, self._looked_at, self._stamp = _neon.Sweeps(), {}, 0.0, None, None
        self.space_file = None                                        # the whole room measured (stage.rig.space), for the illusions
        self.form_file = None                                         # the measured form (stage.rig.form), for the looks of stage.mapping.forms
        self.run, self.gone, self.soon = None, False, False           # the running `blocks` transition (stage.walltrans.Run.frame); its wall broke away and the look is not off yet; one may come
        self.wall = None                                              # what the transition's wall is made of: dict(values, model, rise) as they were when it began
        self.fade, self._change, self.due = 1.0, None, None           # another look: the old one dims, `due` is it at the darkest moment (the engine applies it), and it comes up
        self.rise, self._rise, self._again = 1.0, None, False                             # how far the blocks may push, and where a rise stands: dict(part, t, first)
        self.loop = 0.0                                               # seconds after which everything must be as it was (stage.bake.looks); 0 in a show, which goes on
        from . import handplay, things, touches
        self.play, self.touches = handplay.Player(self), touches.Answers()      # hands that play with the room; what the light on a touched thing does, whoever touched it
        self.things = things.Finder()                                        # the real things: `things.want(sset)` gives the newest, or None (stage.mapping.things)
        self.over, self.left_out = (), ()                             # what of the grid is drawn over the mapped picture, from the bottom up (room_layers.Item), and the looks there was no room for; set by the engine each frame
        self.answers = None                                           # who answers when a figure touches a thing (room_layers.answers)
        self.cells = None                                             # what the looks in the grid remember (room_cells.Cells), made with the first one
        self.below = ()                                               # ((a layer, the look or the figures it lies under although the grid shows it above, what that is), ...)
        from .drop import Drop
        self.drop, self._strength, self._dim = Drop(), DEFAULTS["room_strength"], None   # the wall goes dark and bursts open on a bar line (stage.mapping.drop); the brightness that is asked for
        self.mudras, self.bar = _mudras.Player(), 0.0                  # what the hands hold (stage.mapping.mudras); where the music is, in bars
        self.sweeps.hands.show = self.mudras.tell
        self.ready = "off"                                            # which ready-made wall look is on, by its numbers (stage.mapping.wall_looks.which); set by the engine
        self.space_says = ""                                          # the illusions: "working" while the room is worked out, or why they cannot be shown; "" all is well or none is wanted
        self.depth_says = ""                                          # neon in depth: "working" while its lines are worked out, or why it cannot be shown; "" all is well or it is not wanted
        self.passed, self._bar_was = 0.0, 0.0                          # how many waves of light have gone from near to far (neon in depth)
        self.lean = ""                                                # "simple": no waves, no fine lines; "off": never drawn (stage.lean.gate)

    @property
    def on(self):
        return (self.values["room_on"] > 0.002 or self.in_room) and self.lean != "off"

    @property
    def in_room(self):
        """A `blocks` transition runs on the mapped walls."""
        return self.run is not None and bool(self.run.get("room")) and not self.lean

    def geometry(self, size):
        """The measured room, or one flat wall when there is none. Read again when the file changes."""
        from . import blocks as B
        now, size = time.monotonic(), tuple(size)
        if self._looked_at != self.room_file or now >= self._look_again:      # asking for the file in every frame costs milliseconds on a busy machine
            self._look_again, self._looked_at, stamp = now + 1.0, self.room_file, None
            try:
                stamp = self.room_file.stat().st_mtime_ns if self.room_file is not None else None
            except OSError:
                pass
            if (self.room_file, stamp) != self._stamp:
                self._stamp = self.room_file, stamp
                self._geometry.clear()
                self._space.clear()
        if size not in self._geometry:                                 # one for each size: several outputs are drawn in every frame
            stamp = self._stamp[1]
            if len(self._geometry) > 8:
                self._geometry.clear()
                self._space.clear()
            try:
                g = B.load(self.room_file) if stamp is not None else B.flat(size)
            except (ValueError, KeyError, OSError, TypeError):         # a broken file: as without one
                g = B.flat(size)
            self._geometry[size] = g
        return self._geometry[size]

    def space(self, size):
        """The room and the viewer's place: what everything solid is placed and turned by (stage.mapping.facing)."""
        from . import blocks as B, facing
        g, v = self.geometry(size), self.values
        key, size = (v["room_seen"], v["room_vx"], v["room_vy"], v["room_vz"]), tuple(size)
        had = self._space.get(size)
        if had is None or had[0] != key or had[1].g is not g:
            had = self._space[size] = (key, facing.Space(g, B.viewer(g, *key)))
        return had[1]

    def after(self):
        """This frame's picture is drawn: time for what the next one needs."""
        if self.on:
            self.sweeps.hands.prepare()
        if self.cells is not None:
            self.cells.after()

    def frame(self, values, dt, level=1.0, dark=False, frozen=False, limiter=False, loud=0.0, sig=None, wall=None):
        """values: comp values by name (missing ones keep their default); loud: 0..1, the music's level."""
        for k in NAMES:
            v = values.get(k)
            if isinstance(v, (int, float)) and math.isfinite(v):
                self.values[k] = float(v)
        if self._dim is None or isinstance(values.get("room_strength"), (int, float)):
            self._strength = self.values["room_strength"]
        was, self._dim = self._dim, None if int(round(self.values["room_kind"])) == 6 or self.drop.light >= 1.0 else self.drop.light      # neon plays a drop with its phrase, the others with their brightness
        if self._dim is not None or was is not None:
            self.values["room_strength"] = self._strength * (1.0 if self._dim is None else self._dim)
        self.level = 0.0 if dark else min(max(float(level), 0.0), 1.0)
        self.dt, self.run = 0.0, wall
        if wall is None:
            self.wall = None
        elif self.wall is None:
            self.wall = dict(values=dict(self.values), model=self.model, rise=self.rise, looked=False)
        if self.values["room_on"] <= 0.002:
            self.gone, self.rise, self._rise, self._again = False, 1.0, None, False
        if frozen:
            self._bar_was = self.bar
            return
        dt = min(max(float(dt), 0.0), 0.25)
        loud = min(max(float(loud), 0.0), 1.0)
        slow = (CALM_S if limiter else RISE_S) if loud > self.loud else (CALM_S if limiter else FALL_S)
        self.loud += (loud - self.loud) * (1.0 - math.exp(-dt / slow))
        self.dt = dt
        if self.leads:
            self.drop.frame(dt, limiter, self.sweeps.played(1.0, self.bar, limiter)[1])
        self._changing(dt)
        if self.values["room_on"] > 0.002:
            self._rising(dt)
        if self.values["room_on"] > 0.002 or wall is not None:
            if self._beat is None:
                from .blocks import Beat
                self._beat = Beat()
            self.beat = self._beat.step(sig or dict(level=loud), dt, self.values["room_music"] / 0.3 if self.values["room_music"] < 0.3 else 1.0 + (self.values["room_music"] - 0.3), limiter)
        if self.values["room_on"] > 0.002:
            self.mudras.frame(dt, self.bar, limiter)
            self.play.frame(dt, sig, limiter)
            if self.leads:                                             # (a cell of the grid follows the show's, room_cells.Cells)
                self.sweeps.hands.come = self.drop.come
            self.sweeps.frame(self.play.values(self.values), sig or dict(level=loud), dt, limiter, self.loop, self.bar)
            if self.leads:
                self.sweeps.act = self.drop.act(self.sweeps.act)
            if self.leads and self.drop.broke and self.sweeps.hands.on:
                self.sweeps.cast(sure=True)
        else:
            self.play.off()
        self.touches.frame(dt, self.things.now, limiter)
        gone, self._bar_was = self.bar - self._bar_was, self.bar
        gone = (gone if 0.0 <= gone <= 2.0 * dt + 0.02 else 0.5 * dt) / max(self.values["room_pass_bars"], 1.0)      # the clock jumped, or stood still in a freeze: the wave does not
        self.passed = (self.passed + (min(gone, 0.25 * dt) if limiter else gone)) % 65536.0
        self._look(dt, loud)
        speed = self.values["room_speed"]
        if self.loop and speed:                                        # whole bands pass in a loop, at least one
            speed = math.copysign(max(1.0, round(abs(speed) * self.loop)) / self.loop, speed)
        if limiter:
            most = CALM_HZ / (FINE if self.values["room_fine"] > 0.02 else 1)
            speed = min(max(speed, -most), most)
        self.phase = (self.phase + dt * speed) % 65536.0
        pace = min(1.0, 0.25 + 3.0 * abs(speed))
        self.t = (self.t + dt * pace) % 65536.0 if not self.loop else _time.Clock((self.t + dt * pace) % (self.loop * pace), self.loop * pace)


    def change(self, look, seconds):
        """Go over to another look within `seconds`; at once with 0."""
        self._change = dict(look=dict(look), t=0.0, long=max(float(seconds), 0.0), told=False)

    def _changing(self, dt):
        c, self.due = self._change, None
        if c is None:
            self.fade = 1.0
            return
        c["t"] += dt
        x = 1.0 if c["long"] <= 0 else min(c["t"] / c["long"], 1.0)
        if x >= 0.5 and not c["told"]:
            c["told"], self.due = True, c["look"]
        self.fade = min(self.fade, max(1.0 - 2.0 * x, 0.0)) if x < 0.5 else 2.0 * x - 1.0
        if c["long"] <= 0 or x >= 1.0:
            self.fade, self._change = 1.0, None

    def raise_(self, do):
        """go: the shape sinks if it stands out, comes up, stays, and sinks again (again and again with `room_rise_again`); stop: back to standing out."""
        self._rise = dict(part="sink" if self.rise > 0.01 else "up", t=0.0, first=self.rise) if do == "go" else dict(part="back", t=0.0, first=self.rise) if self.rise < 1.0 else None

    def _rising(self, dt):
        """One step of a rise: smooth at every end, whatever is changed meanwhile."""
        again = self.values["room_rise_again"] > 0.5
        if again != self._again:                                          # the control alone can start it and end it, so MIDI, sound and agents can too
            self._again = again
            if self._rise is None or not again:
                self.raise_("go" if again else "stop")
        r = self._rise
        if r is None:
            return
        up, hold = max(self.values["room_rise_s"], 0.2), self.values["room_rise_hold"]
        long = dict(up=up, hold=hold, sink=up * (1.0 if r["first"] >= 1.0 else max(r["first"], 0.1)), back=up * max(1.0 - r["first"], 0.1), rest=0.25 * up)[r["part"]]
        r["t"] += dt
        k = min(r["t"] / long, 1.0) if long > 0 else 1.0
        k = k * k * (3.0 - 2.0 * k)
        self.rise = dict(up=k, hold=1.0, sink=r["first"] * (1.0 - k), back=r["first"] + (1.0 - r["first"]) * k, rest=0.0)[r["part"]]
        if r["t"] < long:
            return
        done = r.setdefault("done", False)
        if r["part"] == "back":
            self._rise = None
        elif r["part"] == "sink" and done and self.values["room_rise_again"] <= 0.5:
            self._rise = None                                             # it stays flat until the next one
        else:
            self._rise = dict(part=dict(sink="rest", rest="up", up="hold", hold="sink")[r["part"]], t=0.0, first=1.0 if r["part"] == "hold" else self.rise, done=done or r["part"] == "hold")

    def _look(self, dt, loud):
        """The one point every eye follows: it glides, and after a jump it arrives in about a third of a second."""
        v, t = self.values, self.t
        self._since += dt
        if v["room_watch"] > 0.75:
            self._goal = [v["room_x"], v["room_y"]]
        elif v["room_watch"] > 0.25 and not self.loop:
            self._hit += (loud - self._hit) * (1 - math.exp(-dt / 0.5))
            if loud > self._hit + 0.12 and self._since > 0.45 or self._since > 6.0:
                self._since = 0.0
                a = (self._goal[0] * 7.13 + self._goal[1] * 3.77 + t * 0.61803) % 1.0
                self._goal = [0.08 + 0.84 * a, 0.12 + 0.76 * ((a * 5.31 + t * 0.31) % 1.0)]
        else:
            self._goal = [0.5 + 0.44 * math.sin(t * _time.rate(t, 0.43)) * math.cos(t * _time.rate(t, 0.11)), 0.5 + 0.40 * math.sin(t * _time.rate(t, 0.31) + 1.3)]
        k = 1 - math.exp(-dt / 0.14)
        self.watch = [a + (b - a) * k for a, b in zip(self.watch, self._goal)]


UNIFORMS = """
uniform sampler2D near;                   // stage.mapping.nearfield: output px to the things' outlines, to the walls' borders
uniform vec2 nearK;                       // window pixel -> 0..1 of that picture
uniform float outK;                       // output px per window px
uniform int look;                         // 1 lines, 2 lines round the show, 3 eyes, 4 and more: thing_look
uniform float wallOver, wallLight;        // the `blocks` transition over whatever this surface shows; the master
uniform sampler2D wallover;               // the transition's wall, over any look
uniform sampler2D wallpic;                // stage.mapping.blocks: the living wall; stage.mapping.forms: a look on the measured form
uniform sampler2D ways;                   // stage.mapping.ways: the way from the foot, along and across the leaf, its number
uniform float tint;                       // the hue the looks of the things begin with
uniform vec4 eyes[28]; uniform float grand; uniform int eyeN;  // places on the surface's own square: u, v (up), half width in its heights, a number
uniform vec4 re;                          // its width / height, its height in window pixels, blinking, threads
uniform vec2 watch;                       // the point they look at, on that square
uniform vec4 ra, rb, rc, rd;              // (on, strength, level, loud) (phase, t, size, width) (fine, wave, hue, range) (film, edge, from, mix)
"""

GLSL = _time.GLSL + """
float r_hash(vec2 p){ vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float r_noise(vec2 p){
  vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
  return mix(mix(r_hash(i), r_hash(i + vec2(1, 0)), u.x), mix(r_hash(i + vec2(0, 1)), r_hash(i + vec2(1, 1)), u.x), u.y);
}
float r_soft(vec2 p){ return 0.55 * r_noise(p) + 0.29 * r_noise(p * 2.03 + 7.1) + 0.16 * r_noise(p * 4.1 + 3.7); }
vec3 r_hue(float h){ return 0.5 + 0.5 * cos(6.28318531 * (h + vec3(0.0, 0.33, 0.67))); }
vec3 r_pure(float h){ vec3 c = r_hue(h); float lo = min(c.r, min(c.g, c.b)), hi = max(c.r, max(c.g, c.b)); return (c - lo) / max(hi - lo, 1e-3); }
// bands with soft edges; w: share of a band that is lit; px: how much of a band one pixel covers, so that it never flickers
float r_band(float x, float w, float px){ float d = abs(fract(x + 0.5) - 0.5); float s = max(0.10, 1.2 * px); return smoothstep(w * 0.5 + s, w * 0.5 - s * 0.5, d) * clamp(1.3 - 1.6 * px, 0.0, 1.0); }
// ---- eyes
float r_line(float d, float w, float aa){ return smoothstep(w + aa, w - aa, d); }
// e: 1 is half the eye's width, y up; to: where it looks; open: 0..1; n: its number; aa: one pixel; pic: the show, for its iris
vec4 r_eye(vec2 e, vec2 to, float open, float n, float aa, vec3 tint, vec3 tint2, vec4 pic){
  float x = e.x, bend = max(1.0 - x * x, 0.0);
  float top = 0.53 * open * pow(bend, 0.72) * (1.0 + 0.10 * x), low = 0.39 * open * pow(bend, 0.95) * (1.0 - 0.12 * x);
  float in_ = min(top - e.y, e.y + low);                                       // inside between the lids
  float ball = smoothstep(-aa, aa, in_) * step(abs(x), 1.0);
  vec2 at = to * vec2(0.27, 0.13);
  vec2 d = (e - at) / vec2(1.0 - 0.10 * abs(to.x), 1.0 - 0.06 * abs(to.y));     // turned away, a disc looks narrower
  float r = length(d), R = 0.385, pu = R * (0.34 + 0.05 * sin(rb.y * turns(0.7) + n * 40.0) + 0.16 * ra.w);
  vec2 dir = d / max(r, 1e-4);
  // the white: a ball, darker towards its rim and under the upper lid, a little warm in the corners
  float round_ = sqrt(max(1.0 - 0.72 * dot(e, e), 0.0));
  float shade = smoothstep(0.0, 0.26, top - e.y) * 0.78 + 0.22;
  vec3 white = mix(vec3(0.95, 0.30, 0.16), vec3(1.45, 1.30, 1.06), smoothstep(1.02, 0.55, abs(x))) * (0.10 + 0.95 * round_ * round_);
  float vein = r_soft(vec2(atan(e.y, abs(x) - 1.35) * 9.0 + n * 9.0, length(e) * 3.0));
  white *= 1.0 - 0.22 * smoothstep(0.40, 0.95, abs(x)) * smoothstep(0.52, 0.60, vein);
  // the iris: threads from the pupil outwards in two layers, a bright ruff round the pupil, a dark ring outside
  float q = clamp((r - pu) / max(R - pu, 1e-3), 0.0, 1.0);
  float f1 = r_noise(dir * 15.0 + vec2(q * 1.3 + n * 31.0, 0.0)), f2 = r_noise(dir * 34.0 + vec2(n * 17.0, q * 2.6)), f3 = r_noise(dir * 7.0 + q * 2.2 + n * 5.0);
  float ruff = exp(-pow((q - 0.24 - 0.07 * (f3 - 0.5)) / 0.10, 2.0));
  float fib = 0.40 + 0.75 * smoothstep(0.30, 0.80, f1) + 0.40 * smoothstep(0.42, 0.85, f2);
  vec3 iris = mix(tint2, tint, smoothstep(0.10, 0.62, q + 0.25 * (f3 - 0.5))) * fib + (0.55 * tint2 + 0.35) * ruff * (0.55 + 0.9 * f2);
  iris *= mix(1.0, 0.05, smoothstep(0.66, 0.98, q)) * (0.75 + 0.55 * smoothstep(0.35, -0.35, dot(dir, normalize(vec2(-0.5, 0.8))) * r / R));   // lit from the other side, as a cup
  iris *= 2.1;                                                                 // on a wall the iris must outshine the white
  iris = mix(iris, pic.rgb * (0.55 + 0.75 * fib) * mix(1.15, 0.25, smoothstep(0.80, 1.0, q)), pic.a);
  float px = aa * 1.2;
  vec3 c = mix(iris, white, smoothstep(R - 0.012 - px, R + 0.012 + px, r));
  c *= 1.0 - 0.30 * exp(-max(r - R, 0.0) * 22.0) * step(R, r);                   // a soft shadow beside the ring
  c *= smoothstep(pu - px, pu + px + 0.012, r) * 0.985 + 0.015;
  c *= shade;
  // light on the wet surface: one window, one small answer to it
  float g1 = length((d - vec2(-0.115, 0.125)) * vec2(1.0, 1.25)), g2 = length(d - vec2(0.105, -0.115));
  c += vec3(1.15) * smoothstep(0.064 + px, 0.040 - px, g1) + vec3(0.55, 0.62, 0.75) * smoothstep(0.034 + px, 0.012, g2);
  c += 0.5 * smoothstep(0.045, 0.0, abs(e.y + low - 0.022)) * vec3(0.9, 0.95, 1.0) * bend * open;     // a wet line on the lower lid
  // the lids: a bright rim, and fine lines that repeat it further out and fade
  float rim = min(abs(in_), 9.0), out_ = -in_;
  float ends = smoothstep(1.0, 0.90, abs(x));
  vec3 gold = mix(vec3(1.9, 0.86, 0.16), vec3(2.0, 1.35, 0.55), 0.5 + 0.5 * sin(x * 4.0 + rb.y * turns(0.8) + n * 30.0)) * (0.80 + 0.35 * bend);     // light runs along it
  float line = r_line(rim, 0.016 + 0.5 * aa, aa) * 1.25;
  float crease = e.y > 0.0 ? top + 0.075 + 0.05 * bend : -low - 0.055;
  float two = r_line(abs(e.y - crease), 0.006 + 0.5 * aa, aa) * smoothstep(0.88, 0.60, abs(x)) * 0.75;
  float lash = 0.0;
  if (e.y > top) {                                                            // lashes: strokes that lean outwards
    float h_ = (e.y - top) / 0.15, s = (x - 0.10 * h_ * sign(x) * abs(x)) * 21.0;
    lash = smoothstep(0.30, 0.0, abs(fract(s) - 0.5) / max(1.0 - h_, 0.05) - 0.10) * smoothstep(1.0, 0.55, h_ + 0.35 * r_hash(vec2(floor(s), n * 100.0))) * smoothstep(0.92, 0.72, abs(x)) * 0.55 * open;
  }
  float glow = exp(-max(out_, 0.0) * 7.0) * step(0.0, out_) * 0.42 * smoothstep(1.07, 0.82, abs(x)) * smoothstep(0.79, 0.62, abs(e.y));
  vec3 lids = gold * ((line + two + lash) * ends + glow);
  float cover = max(ball, clamp(line * ends, 0.0, 1.0));
  return vec4(c * ball * (1.0 - clamp(line * ends, 0.0, 1.0)) + lids, max(cover, clamp((two + lash) * ends + glow, 0.0, 1.0)));
}
vec3 r_threads(vec2 q, float amount){                                          // fine threads that cross and wave, light running along them
  vec3 c = vec3(0.0);
  for (int i = 0; i < 4; i++) {
    float k = float(i), a = k * 0.7854 + 0.10 * sin(rb.y * turns(0.07) + k);
    vec2 d = vec2(cos(a), sin(a));
    float x = dot(q, d), y = dot(q, vec2(-d.y, d.x));
    float w = x + 0.33 * sin(y * 1.3 + rb.y * turns(0.40) + k * 2.0) + 0.16 * sin(y * 3.1 - rb.y * turns(0.60) + k);
    float px = max(fwidth(w), 1e-4), l = abs(fract(w) - 0.5);
    float fine = r_line(l, 0.010 + 0.6 * px, px) * min(1.0, 0.028 / px + 0.35) + 0.24 * exp(-l * 8.0);
    float run = 0.30 + 0.95 * pow(0.5 + 0.5 * sin(y * 1.7 - rb.y * turns(1.6) + k * 1.9 + floor(w) * 2.4), 5.0);
    vec3 one = mod(k, 2.0) < 0.5 ? vec3(2.3, 1.05, 0.20) : 1.05 * r_hue(rc.z + 0.20 + 0.16 * (k - 1.0) * rc.w + 0.05 * sin(rb.y * turns(0.05)));      // gold, and violet to blue
    c += fine * run * one;
  }
  return c * 0.85 * amount;
}
vec3 room_eyes(vec2 lc, vec2 p, vec3 film){
  vec2 q = vec2(lc.x * re.x, lc.y);                                            // upright, in heights of the surface
  float n0 = r_soft(q * 3.0 + drift(vec2(0.02), rb.y)), loud = ra.w;
  vec3 back = (r_hue(rc.z + 0.24 + 0.16 * rc.w * (n0 - 0.5)) * vec3(0.16, 0.05, 0.20) + vec3(0.004, 0.002, 0.016)) * (0.10 + 1.8 * n0 * n0 * n0);
  back += r_threads(q * re.y / (1.9 * rb.z), re.w);
  vec3 rays = vec3(0.0);
  float shut = 1.0;                                                           // nothing of the threads runs through an eye
  vec3 c = vec3(0.0);
  for (int i = 0; i < eyeN; i++) {
    vec4 s = eyes[i];
    vec2 e = vec2((lc.x - s.x) * re.x, lc.y - s.y) / s.z;
    if (abs(e.x) > (grand > 0.0 ? 9.0 : 1.75) || abs(e.y) > (grand > 0.0 ? 9.0 : 1.35)) continue;
    float aa = 1.0 / max(s.z * re.y, 1.0);                                     // one window pixel in the eye's units
    vec2 to = vec2((watch.x - s.x) * re.x, watch.y - s.y);
    to = to / (length(to) + 0.55);
    float wake = smoothstep(0.10 + 0.55 * s.w, 0.45 + 0.55 * s.w, ra.x);          // they open one after the other as the look comes in
    float often = rate(0.055 * (0.6 + s.w), 1.0), beat = fract(rb.y * often + s.w * 7.0);
    float blink = re.z <= 0.0 ? 1.0 : smoothstep(0.0, 1.0, abs(beat - 0.5) * 2.0 * 26.0 / (0.6 + re.z) - 0.10) ;
    if (r_hash(vec2(loop_ > 0.0 ? 0.0 : floor(rb.y * often + s.w * 7.0), s.w * 91.0)) > re.z * 1.25) blink = 1.0;
    float open = wake * mix(0.03, 1.0, blink) * (0.90 + 0.10 * loud);
    float h = rc.z + rc.w * (s.w * 0.9 + rate(0.02, 1.0 / max(rc.w, 0.01)) * rb.y);
    vec3 t1 = mix(r_hue(h), r_pure(h), 0.75), t2 = mix(r_hue(h + 0.3), r_pure(h + 0.16 + 0.22 * s.w), 0.6);
    // rays of gold stand round every eye, like lashes of light; round a great one they fill the surface
    float an = atan(e.y * 1.35, e.x), ro = length(e * vec2(0.86, 1.45)), many = grand > 0.0 ? 40.0 : 26.0;
    float comb = pow(0.5 + 0.5 * cos(an * many + (grand > 0.0 ? 2.2 * sin(ro * 5.0 - rb.y * turns(0.7)) : 2.0 * sin(rb.y * turns(0.5) + s.w * 9.0))), 3.0);
    if (grand > 0.0)
      rays += (0.10 + comb) * mix(vec3(2.1, 0.90, 0.14), 1.6 * r_pure(rc.z + 0.62 + 0.5 * ro - rb.y * rate(0.05, 1.0)), smoothstep(0.85, 1.7, ro)) * smoothstep(0.55, 0.92, ro)
              * (0.62 + 0.38 * sin(ro * 11.0 - rb.y * turns(1.4))) * exp(-max(ro - 1.0, 0.0) * 0.75) * open;
    else rays += (0.25 + 0.75 * comb) * vec3(1.6, 0.66, 0.10) * exp(-max(ro - 0.72, 0.0) * 6.0) * 0.55 * open;
    if (abs(e.x) > 1.08 || abs(e.y) > 0.80) continue;
    vec2 ir = (e - to * vec2(0.27, 0.13)) / 0.385;
    vec4 pic = vec4(texture(scene, clamp(0.5 + 0.5 * ir * vec2(0.5625, 1.0), 0.0, 1.0)).rgb, i == 0 ? (grand > 0.0 ? 1.0 : rd.x) : 0.0);
    if (grand > 0.0) pic.rgb = pow(pic.rgb, vec3(0.7)) * 2.6;                    // the film in the great eye, bright enough for a dark cloth
    vec4 k = r_eye(e, to, open, s.w, aa, t1, t2, pic);
    c = mix(c, k.rgb, k.a); shut *= 1.0 - k.a * smoothstep(0.0, 0.3, wake);
    shut *= 1.0 - 0.55 * exp(-max(length(e * vec2(0.9, 1.5)) - 0.75, 0.0) * 9.0) * wake;
  }
  c = c + (grand > 0.0 ? back * 0.25 + rays : back + rays) * shut;
  vec2 d2 = texture(near, p * nearK).rg;
  c += rd.y * 0.45 * exp(-min(d2.r, d2.g) / 4.0) * vec3(1.3, 0.72, 0.24) * shut;
  c *= ra.y * (0.92 + 0.35 * loud);
  c = 1.0 - exp(-c * 1.45);
  c += (r_hash(p + fract(rb.y) * 61.0) - 0.5) / 255.0;                           // a grain of one step keeps soft shades from banding
  c = max(c, 0.0) * ra.z;
  vec3 with = mix(1.0 - (1.0 - clamp(film, 0.0, 1.0)) * (1.0 - c), c, rd.w);
  return mix(film, with, ra.x);
}
vec3 room_look(vec2 p, vec3 film){
  vec2 d2 = texture(near, p * nearK).rg;
  float things = d2.r, walls = d2.g;
  float d = min(things + 4000.0 * smoothstep(0.5, 1.0, rd.z), walls * 1.15 + 4000.0 * smoothstep(0.5, 0.0, rd.z));
  vec2 q = p * outK;
  float loud = ra.w, n = rc.y <= 0.0 ? 0.5 : r_soft(q / 170.0 + drift(vec2(0.03, -0.02), rb.y));
  float x = d / rb.z + (n - 0.5) * 2.0 * rc.y - rb.x;
  float px = outK / rb.z;                                                    // bands a pixel covers, but for the waves
  float wide = min(rb.w * (1.0 + 0.5 * loud), 0.95);
  float big = r_band(x, wide, px), thin = r_band(x * 3.0, 0.22, px * 3.0) * rc.x * (1.0 - big);
  float h = rc.z + rc.w * (d * 0.0011 - rb.y * rate(0.035, 1.0 / max(rc.w, 0.01)) + n * 0.7);
  vec3 a = r_hue(h), b = r_hue(h + 0.45 * rc.w);
  vec3 f = film / max(max(film.r, max(film.g, film.b)), 0.25);
  a = mix(a, f, rd.x); b = mix(b, f.gbr * 0.5 + f * 0.5, rd.x);
  vec3 c = a * big * 1.15 + b * thin * 0.75 + a * 0.10;
  c += rd.y * (exp(-max(things - 1.0, 0.0) / 7.0) * mix(vec3(1.0, 0.85, 0.5), a, 0.35) * 1.25 + exp(-walls / 5.0) * mix(vec3(0.4, 0.9, 1.0), a, 0.35));
  c *= ra.y * (0.85 + 0.55 * loud);
  c = (1.0 - exp(-c * 1.55)) * ra.z;
  float on = ra.x * (look == 2 ? exp(-min(d, walls) / (2.5 * rb.z)) : 1.0);
  vec3 with = look == 2 ? 1.0 - (1.0 - clamp(film, 0.0, 1.0)) * (1.0 - c) : mix(1.0 - (1.0 - clamp(film, 0.0, 1.0)) * (1.0 - c), c, rd.w);
  return mix(film, with, on);
}
// ---- the inside of a thing
vec3 r_cells(vec2 q){                                                          // a scale's number, the way to its rim, its height in the row
  float row = floor(q.y), best = 9.0; vec3 r = vec3(0.0);
  for (int k = 1; k >= -1; k--) {                                             // rows lie over each other like tiles, tips towards the leaf's tip
    float y = row + float(k), x = q.x + 0.5 * mod(y, 2.0);
    vec2 c = vec2(floor(x) + 0.5, y), d = vec2(x - c.x, q.y - y);
    float rim = 0.62 - length(vec2(d.x * 1.12, d.y * (d.y > 0.0 ? 0.62 : 1.0)));
    if (rim > 0.0 && float(-k) < best) { best = float(-k); r = vec3(r_hash(c + 3.7), rim, d.y); }
  }
  return r;
}
vec3 thing_look(vec2 p, vec3 film){
  vec2 uv = p * nearK, size = vec2(textureSize(ways, 0));
  vec4 g = texture(ways, uv);
  int number = int(texelFetch(ways, ivec2(uv * size), 0).a + 0.5);
  if (g.r <= 0.0 && number == 0) return film;                                  // not worked out here (no OpenCV)
  float inn = texture(near, uv).r, way = g.r, a = g.g, b = g.b, ab = abs(b), T = rb.y, loud = ra.w, id = float(number);
  float cell = max(rb.z * 0.30, 6.0), px = outK;                               // output px: one scale; one window pixel
  float da = clamp(fwidth(a), 1e-4, 0.03), db = clamp(fwidth(b), 1e-4, 0.03);
  int kind = look == 12 ? (number * 5 + 1) % 8 : look - 4;                      // on neighbouring leaves never the same
  vec3 A = r_pure(tint), B = r_pure(tint + 0.15), W = mix(vec3(1.0), B, 0.22);  // the colour, a warmer one, nearly white
  float edge = 0.8 * smoothstep(6.5, 1.5, inn), body = 0.45 + 0.55 * smoothstep(0.0, 16.0, inn);   // round towards the edge
  // light leaves the foot, climbs the stem and runs out to the tip
  float ph = fract(way / (rb.z * 5.0) - T * rate(0.24, 1.0)), head = smoothstep(1.0, 0.975, ph), pulse = (pow(ph, 7.0) + 0.7 * pow(ph, 60.0)) * head;
  vec3 run = mix(A, W, pow(ph, 24.0)) * pulse * (1.5 + loud);
  vec3 c;
  if (number == 0 || kind == 0) {
    // fibres that follow the way, and sparks carried along them
    float across_ = number == 0 ? inn * 0.16 : b * 34.0 + 1.6 * sin(a * 7.0 + id);
    float fib = r_noise(vec2(across_, way * 0.012) + drift(vec2(0.0, -0.10), T)), fib2 = r_noise(vec2(across_ * 2.3 + 9.0, way * 0.020) + drift(vec2(0.0, -0.35), T));
    float strand = smoothstep(0.35, 0.85, fib), spark = pow(fib2, 6.0) * 2.2;
    c = A * (0.13 + 0.42 * strand) * body + mix(A, W, 0.6) * spark * (0.5 + strand) + run * (0.55 + 0.75 * strand) + edge * B * (0.30 + 0.8 * pulse);
  } else if (kind == 1) {                                                      // veins: a midrib, side veins that leave it forwards, a net between them
    float bent = a - ab * (1.0 - 0.75 * ab), n = 8.0;
    float v = abs(fract(bent * n + 0.25 * step(0.0, b)) - 0.5) / n;             // the two sides do not meet
    float thin = mix(0.0075, 0.0015, smoothstep(0.0, 0.42, ab)), side = smoothstep(thin + 1.4 * da, thin * 0.3, v) * smoothstep(0.0, 0.03, a);
    float ribw = mix(0.018, 0.003, clamp(a, 0.0, 1.0)), rib = smoothstep(ribw + 1.2 * db, ribw * 0.4, ab);
    float net = smoothstep(0.10, 0.0, abs(r_soft(vec2(bent * 46.0, b * 38.0) + id * 7.0) - 0.5)) * 0.20 * rc.x;
    float go = pow(0.5 + 0.5 * cos(6.2832 * (0.55 * a + 1.1 * ab - T * rate(0.20, 1.0) + id * 0.17)), 5.0);      // light runs out through them
    float lit = max(rib, side);
    c = A * body * (0.13 + 0.22 * go) + net * A * (0.6 + go) + lit * mix(B * 0.55, W * 1.5, go) + edge * B * 0.35;
  } else if (kind == 2) {                                                      // scales, each a little dome, a wave of light over them
    vec3 s = r_cells(vec2(p.x, p.y) * outK / cell);
    float wv = pow(0.5 + 0.5 * sin(way * 0.030 - T * turns(1.5) + s.x * 1.1), 3.0), dome = smoothstep(0.0, 0.42, s.y);
    c = mix(A * 0.16, mix(A, B, s.x), 0.18 + 0.82 * wv) * (0.30 + 0.85 * dome) * smoothstep(0.0, 0.05 + 1.5 * px / cell, s.y);
    c += W * 0.55 * wv * smoothstep(0.16, 0.05, abs(s.z - 0.10) + 0.6 * max(0.35 - s.y, 0.0)) + edge * B * 0.25;
  } else if (kind == 3) {                                                      // stripes that flow with the leaf, as on a cat
    float n1 = r_soft(vec2(way * 0.012 + id * 5.0, b * 5.0) + drift(vec2(0.0, 0.05), T)), n2 = r_noise(vec2(way * 0.05, b * 16.0 + id));
    float s = way / (rb.z * 0.55) + (n1 - 0.5) * 3.4 + 0.35 * n2 - 1.6 * ab - T * rate(0.22, 1.0), w = clamp(fwidth(s), 1e-4, 0.3);
    float band = abs(fract(s) - 0.5) * 2.0, on = smoothstep(0.52 - w, 0.60 + w, band + 0.10 * (n2 - 0.5));
    c = mix(A * 0.05, mix(A, B, smoothstep(0.55, 1.0, band)) * (0.72 + 0.40 * band), on) * body + W * 0.30 * on * smoothstep(0.88, 1.0, band) + edge * A * 0.2;
  } else if (kind == 4) {                                                      // the film, upright on the leaf
    vec3 f = texture(scene, clamp(vec2(0.5 + b * 0.9, a), 0.0, 1.0)).rgb;
    c = pow(f, vec3(0.75)) * mix(vec3(1.0), A * 1.2 + 0.35, 0.5) * 1.5 + A * 0.05 + edge * (B * 0.6 + run);
  } else if (kind == 5) {                                                      // contour lines that wander inwards
    float s = inn / max(rb.z * 0.17, 5.0) + T * rate(0.35, 1.0) + 0.25 * r_soft(p * outK / 60.0 + id), w = clamp(fwidth(s), 1e-4, 0.4);
    float band = abs(fract(s) - 0.5) * 2.0, line = smoothstep(0.40 - w, 0.62 + w, band), go = pow(0.5 + 0.5 * cos(atan(b, a - 0.5) - T * turns(0.9) + inn * 0.02), 4.0);
    c = line * mix(A * 0.75, mix(B, W, go), 0.25 + 0.75 * go) * (0.75 + 0.6 * go) + A * 0.06 + edge * W * (0.25 + 0.9 * go);
  } else if (kind == 6) {                                                      // one eye along the leaf
    vec2 e = vec2(a - 0.5, -b) / 0.44;                                          // half its width in leaf lengths
    vec2 to = vec2(sin(T * turns(0.43) + id), 0.7 * sin(T * turns(0.31) + 2.0 * id));
    float beat = fract(T * rate(0.05, 1.0) + id * 0.37), blink = re.z <= 0.0 ? 1.0 : smoothstep(0.0, 1.0, abs(beat - 0.5) * 36.0 - 0.1);
    vec4 k = r_eye(e, to, mix(0.03, 0.96, blink), fract(id * 0.37), max(da, db) / 0.44, A, B, vec4(0.0));
    k.rgb *= mix(vec3(1.0), 1.5 * W, smoothstep(0.36, 0.40, length(e - to * vec2(0.27, 0.13))));      // on a dark leaf the white must carry
    float ring = 0.5 + 0.5 * sin(length(e * vec2(0.8, 1.25)) * 16.0 - T * turns(1.4));
    c = mix(A * (0.07 + 0.16 * ring * ring) * body + edge * B * 0.35, k.rgb * mix(vec3(1.0), B, 0.25), k.a);
  } else {                                                                     // filling up: a level of water that rises and falls
    float lv = 0.5 - 0.60 * cos(T * turns(0.42) + id * 1.1), s = a + 0.014 * sin(b * 24.0 + T * turns(2.2)) + 0.008 * sin(b * 41.0 - T * turns(1.7)) - lv;
    float under = smoothstep(da, -da, s);
    vec2 k = p * outK / (0.8 * max(rb.z, 20.0));
    float ca = 1.0 - abs(2.0 * r_soft(k + 0.6 * r_noise(k * 0.8 + drift(vec2(0.21), T)) + drift(vec2(0.10, -0.07), T)) - 1.0);           // light through moving water
    vec3 wet = mix(A * 0.34, B * 0.80, smoothstep(-0.75, 0.0, s)) * (0.45 + 0.65 * ca) + mix(A, W, 0.45) * pow(ca, 9.0) * 0.95;
    c = mix(A * 0.06, wet * body, under) + exp(-abs(s) / max(0.010, da)) * W * 1.1 + exp(-abs(s) * 14.0) * B * 0.18 + edge * A * 0.35;
  }
  c *= ra.y * (0.95 + 0.45 * loud);
  c = 1.0 - exp(-max(c, 0.0) * 1.55);
  c = max(c + (r_hash(p + fract(T) * 61.0) - 0.5) / 255.0, 0.0) * ra.z;
  vec3 with = mix(1.0 - (1.0 - clamp(film, 0.0, 1.0)) * (1.0 - c), c, rd.w);
  return mix(film, with, ra.x);
}
vec3 room_wall(vec2 p, vec3 behind){                                            // the wall while blocks come or go: light, and what it hides
  vec2 uv = p * nearK; vec4 c = texture(wallover, uv);
  if (wallOver > 1.5) return mix(behind, c.rgb * wallLight + behind * (1.0 - c.a), clamp(wallOver - 2.0, 0.0, 1.0) * ra.x);      // not a wall: drawn hands that play with the room
  return mix(behind, c.rgb * smoothstep(1.5, 5.0, texture(near, uv).r) * wallLight + behind * (1.0 - c.a), wallOver);
}
vec3 room_blocks(vec2 p, vec3 film){                                            // the living wall, drawn beforehand for the whole output
  vec2 uv = p * nearK;
  vec3 c = texture(wallpic, uv).rgb * (look >= 17 ? 1.0 : smoothstep(1.5, 5.0, texture(near, uv).r)) * ra.z;     // the usual dark margin round real things; neon has its own
  vec3 with = mix(1.0 - (1.0 - clamp(film, 0.0, 1.0)) * (1.0 - c), c, rd.w);
  return mix(film, with, ra.x);
}
vec3 room_form(vec2 p, vec3 film){                                              // the same for a look on the measured form, which is dark by itself where nothing is
  vec3 c = texture(wallpic, p * nearK).rgb * ra.z;
  return mix(film, mix(1.0 - (1.0 - clamp(film, 0.0, 1.0)) * (1.0 - c), c, rd.w), ra.x);
}
"""


def eye_uniforms(state, surface_size, spots, watch_uv, scale=1.0, grand=False):
    """What the eyes on one surface need: its (width, height) in output px, its places, and the watched point on its own square."""
    v = state.values
    n = min(int(round(v["room_count"])), len(spots), MOST_EYES)
    flat = [x for s in spots[:n] for x in s] + [0.0] * (4 * (MOST_EYES - n))
    w, h = surface_size
    return dict(eyes=flat, eyeN=n, grand=float(grand), re=(w / max(h, 1e-6), h * scale, v["room_blink"], 0.0 if state.lean == "simple" else v["room_fine"]), watch=watch_uv)


def uniforms(state, counts):
    """The four vectors. Without things (or without walls) the lines flow from what there is."""
    v = dict(state.values, **(dict(room_wave=0.0, room_fine=0.0) if state.lean == "simple" else {}))
    way = v["room_from"]
    if not counts[0]:
        way = max(way, 0.5)
    if not counts[1] and counts[0]:
        way = min(way, 0.5)
    return dict(ra=(v["room_on"] * state.fade, v["room_strength"], state.level, state.loud * v["room_music"]),
                rb=(state.phase, state.t, max(v["room_size"], 1.0), v["room_width"]),
                rc=(v["room_fine"], v["room_wave"], v["room_hue"], v["room_range"]), rd=(v["room_film"], v["room_edge"], way, v["room_mix"]),
                tint=v["room_tint"], blink=v["room_blink"], loop=getattr(state.t, "loop", 0.0))
