"""Several output windows (two or three projectors), the pure part. No GL, no window system.

    outputs setting      `settings.json` key `outputs`: [{name, display, mode, size}], one entry per output WINDOW.
                         Absent (the default) = one output as before. Entry 0 is the main window (its close button
                         ends the program); entries 1 and 2 are extra windows. `display` is a display index or name
                         (null: for entry 0 "as before", for an extra output the display with its own number), `mode`
                         fullscreen (borderless and floating on that display) or windowed, `size` [w, h] or null.
    OutputsControl       the engine's door: output_add / output_remove / output_set / output_span commands, saved in
                         the setting, with a notice that says whether the change was live or waits for the next start.
    span_layout          the span helper's geometry: N projectors side by side showing one wide picture with an overlap.
    find_display, plan_extra, Parking
                         where an extra window opens, and per-window parking when its display goes and comes back.

Window k shows mapping output k (stage.mapping.outputs; created on first use). With one output the old rule stays:
the window shows the output whose `display` names its display, else the first.
"""
import math

from . import surfaces as S

MAX_WINDOWS = 3
MODES = ("fullscreen", "windowed")
DEFAULT_WINDOW = (1280, 720)
SPAN_GAMMA = 2.2
_FIELDS = ("name", "display", "mode", "size")


# ---------------------------------------------------------------------------------------------- the setting

def _name(v, default):
    if v is None:
        return default
    if not isinstance(v, str):
        raise ValueError("name must be text")
    v = "".join(ch for ch in v if ch.isprintable()).strip()
    if not 1 <= len(v) <= S.MAX_NAME:
        raise ValueError(f"name must be 1..{S.MAX_NAME} characters")
    return v


def _display(v):
    if v is None:
        return None
    if isinstance(v, bool):
        raise ValueError("display must be a display number or name")
    if isinstance(v, int):
        if not 0 <= v < 16:
            raise ValueError("display number must be 0..15")
        return v
    if isinstance(v, str) and 0 < len(v) <= 120 and v.isprintable():
        return v
    raise ValueError("display must be a display number or name")


def _mode(v):
    if v is None:
        return "windowed"
    if v not in MODES:
        raise ValueError("mode must be fullscreen or windowed")
    return v


def _wh(v, what="size"):
    if v is None:
        return None
    if (not isinstance(v, (list, tuple)) or len(v) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) for x in v)
            or not (160 <= v[0] <= 7680 and 90 <= v[1] <= 4320)):
        raise ValueError(f"{what} must be [w, h] with w 160..7680 and h 90..4320")
    return [int(v[0]), int(v[1])]


def default_name(i):
    return "main" if i == 0 else f"output {i + 1}"


def clean_output(raw, i):
    if not isinstance(raw, dict):
        raise ValueError("an output must be an object")
    return dict(name=_name(raw.get("name"), default_name(i)), display=_display(raw.get("display")),
                mode=_mode(raw.get("mode")), size=_wh(raw.get("size")))


def clean_outputs(v):
    """The `outputs` setting: None (one output as before) or a list of 1..MAX_WINDOWS outputs. ValueError otherwise."""
    if v is None:
        return None
    if not isinstance(v, list) or not 1 <= len(v) <= MAX_WINDOWS:
        raise ValueError(f"outputs must be a list of 1..{MAX_WINDOWS} outputs")
    return [clean_output(o, i) for i, o in enumerate(v)]


def config(v):
    """The outputs in use: the setting, or the one default output."""
    return clean_outputs(v) if v is not None else [dict(name="main", display=None, mode="windowed", size=None)]


def clean_program_size(v):
    return _wh(v, "program_size")


# ---------------------------------------------------------------------------------------------- span

def _overlap_px(overlap, unit, widths):
    if isinstance(overlap, bool) or not isinstance(overlap, (int, float)) or not math.isfinite(overlap):
        raise ValueError("overlap must be a number")
    if unit not in ("px", "pct"):
        raise ValueError("unit must be px or pct")
    if unit == "pct":
        if not 0 <= overlap <= 50:
            raise ValueError("overlap is 0..50 % of a projector's width")
        o = min(widths) * overlap / 100.0
    else:
        o = float(overlap)
    if not 0 <= o <= min(widths) / 2.0:
        raise ValueError("overlap must be 0 to half a projector's width")
    return float(round(o, 3))


def span_layout(sizes, overlap, unit="px"):
    """N projectors side by side (left to right, `sizes` = their output sizes) showing one wide picture, each pair
    overlapping by `overlap` (pixels of each projector, or percent of its width). Returns {wall: (W, H) in projector
    pixels, overlap: [px per output], outputs: [{rect: [x, y, w, h] of the program picture (0..1), blend: {left, right}
    band widths in px}]}. The overlap strip shows the same part of the picture on both projectors, and the edge blend
    ramps each projector down across it so the two add up to one."""
    if not 2 <= len(sizes) <= MAX_WINDOWS:
        raise ValueError(f"a span needs 2..{MAX_WINDOWS} outputs")
    widths = [float(w) for w, _ in sizes]
    o = _overlap_px(overlap, unit, widths)
    wall = sum(widths) - (len(widths) - 1) * o
    outs, x = [], 0.0
    for i, w in enumerate(widths):
        outs.append(dict(rect=[x / wall, 0.0, w / wall, 1.0],
                         blend=dict(left=o if i > 0 else 0.0, right=o if i < len(widths) - 1 else 0.0)))
        x += w - o
    return dict(wall=(int(round(wall)), int(max(h for _, h in sizes))), overlap=[o] * len(widths), outputs=outs)


def auto_program_size(wall, lines=720):
    """A program size with the wall's aspect at `lines` lines (width rounded down to an even number, at most 7680)."""
    w = int(wall[0] * lines / float(wall[1]) / 2) * 2
    return (max(160, min(7680, w)), lines)


# ---------------------------------------------------------------------------------------------- the commands

OUTPUT_CMDS = frozenset(["output_add", "output_remove", "output_set", "output_span", "output_place"])


def _index(v, n):
    if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < n:
        raise ValueError(f"index must be 0..{n - 1}")
    return v


def _only(c, allowed):
    bad = [k for k in c if k not in allowed and k not in ("cmd", "g", "target", "adjust")]
    if bad:
        raise ValueError(f"{c.get('cmd')}: unknown field {str(bad[0])[:32]!r}")


class OutputsControl:
    """The output windows as the engine sees them (render thread). The app sets `live = True` when it can open and
    close extra windows while running, watches `rev` and fills `windows` each frame.

        oc = OutputsControl(settings, mapping_store, program_size=(1280, 720))
        oc.command(cmd) -> notice      ValueError for a malformed or impossible command (nothing changes)
        oc.config()                    the outputs in use (the setting or the default one)
        oc.packet()                    the live packet's `outputs` key
    """

    def __init__(self, settings, store, program_size=(1280, 720)):
        self.settings, self.store = settings, store
        self.program_size = tuple(program_size)
        self.live = False
        self.rev = 0
        self.windows = []
        self.notice = None
        self._seq = 0
        self.placer = None                       # a stage.placement.Placer, set by the app: moves the main window live

    def config(self):
        try:
            return config(self.settings.get("outputs") if self.settings is not None else None)
        except ValueError:
            return config(None)

    def _save(self, outs):
        if self.settings is not None:
            self.settings.update(outputs=outs)
        self.rev += 1

    def remember_main(self, display, mode):
        """The main window was put on a display (or in a window) and is to stay there: an `outputs` setting that names
        its place is brought into line. Without one nothing is written (the `monitor` setting says it)."""
        if self.settings is None or self.settings.get("outputs") is None:
            return
        outs = self.config()
        outs[0] = clean_output(dict(outs[0], display=display, mode=mode), 0)
        self._save(outs)

    def _say(self, msg, effect, index=None):
        self._seq += 1
        self.notice = dict(seq=self._seq, msg=msg, effect=effect, index=index)
        return self.notice

    def _effect(self):
        return "live" if self.live else "next_start"

    def command(self, c):
        name = c.get("cmd")
        outs = self.config()
        if name == "output_add":
            _only(c, _FIELDS)
            if len(outs) >= MAX_WINDOWS:
                raise ValueError(f"at most {MAX_WINDOWS} outputs")
            new = clean_output({k: c.get(k) for k in _FIELDS}, len(outs))
            outs.append(new)
            self._save(outs)
            eff = self._effect()
            return self._say(f"output {len(outs)} ({new['name']}) added" + ("" if eff == "live" else ": it opens at the next start"),
                             eff, len(outs) - 1)
        if name == "output_remove":
            _only(c, ("index",))
            i = _index(c.get("index"), len(outs))
            if i == 0:
                raise ValueError("the first output is the main window: it cannot be removed")
            gone = outs.pop(i)
            if self.store is not None:
                self.store.remove_output(i)                # its surfaces go with it, the later ones move down
            self._save(outs)
            eff = self._effect()
            return self._say(f"output {i + 1} ({gone['name']}) removed" + ("" if eff == "live" else ": it closes at the next start"),
                             eff, i)
        if name == "output_set":
            _only(c, ("index",) + _FIELDS)
            i = _index(c.get("index"), len(outs))
            keys = [k for k in _FIELDS if k in c]
            if not keys:
                raise ValueError("output_set needs name, display, mode or size")
            new = dict(outs[i])
            new.update({k: c[k] for k in keys})
            new = clean_output(new, i)
            outs[i] = new
            self._save(outs)
            if i == 0 and any(k != "name" for k in keys):
                return self._say("output 1 (the main window) changes at the next start of Stage", "next_start", i)
            eff = "live" if i == 0 else self._effect()
            return self._say(f"output {i + 1} ({new['name']}) changed" + ("" if eff == "live" else ": at the next start"), eff, i)
        if name == "output_span":
            return self._span(c, outs)
        if name == "output_place":
            if self.placer is None:
                raise ValueError("this Stage cannot move its picture while it runs")
            return self.placer.command(c)
        raise ValueError(f"unknown command {str(name)[:32]!r}")

    def _span(self, c, outs):
        _only(c, ("outputs", "overlap", "unit", "program_size"))
        if "overlap" not in c:
            raise ValueError("output_span needs overlap (pixels, or percent with unit pct)")
        n = c.get("outputs", max(2, len(outs)))
        if isinstance(n, bool) or not isinstance(n, int) or not 2 <= n <= MAX_WINDOWS:
            raise ValueError(f"outputs must be 2..{MAX_WINDOWS}")
        ps = c.get("program_size", "auto")
        if ps not in ("auto", None):
            ps = tuple(clean_program_size(ps))
        new = [dict(o) for o in outs]
        while len(new) < n:
            new.append(dict(name=default_name(len(new)), display=None, mode="fullscreen", size=None))
        sizes = []
        for i, o in enumerate(new[:n]):
            if o["size"]:
                sizes.append(tuple(o["size"]))
            elif i < len(self.store.outputs):
                sizes.append(tuple(self.store.output(i).size))
            else:
                sizes.append(tuple(S.DEFAULT_OUTPUT))
        lay = span_layout(sizes, c["overlap"], c.get("unit", "px"))      # ValueError before anything changes
        if ps == "auto":
            ps = auto_program_size(lay["wall"])
        self.store.apply_span(lay, sizes, [o["name"] for o in new[:n]])
        grew = len(new) > len(outs)
        if grew:
            self._save(new)
        msg = f"span over {n} outputs, {lay['overlap'][0]:g} px overlap, wall {lay['wall'][0]}x{lay['wall'][1]}"
        effect = self._effect() if grew else "live"
        if ps is not None:
            if self.settings is not None:
                self.settings.update(program_size=list(ps))
            if tuple(ps) != self.program_size:
                effect = "next_start"
                msg += f"; program size {ps[0]}x{ps[1]} saved: restart Stage to use it (now {self.program_size[0]}x{self.program_size[1]})"
        if grew and not self.live:
            effect = "next_start"
            msg += "; the new output window opens at the next start"
        self.rev += 1
        return self._say(msg, effect)

    def packet(self):
        saved = self.settings.get("program_size") if self.settings is not None else None
        return dict(config=self.config(), windows=list(self.windows), max=MAX_WINDOWS,
                    program=dict(current=list(self.program_size), saved=saved,
                                 restart=bool(saved) and tuple(saved) != self.program_size),
                    notice=self.notice, place=self.placer.packet() if self.placer is not None else None)


# ---------------------------------------------------------------------------------------------- displays and parking

def find_remembered(infos, remembered):
    """Index in `infos` ((name, width, height, x, y) each) of a remembered (name, w, h) display, or None. Found by
    (name, size) so it survives Windows reordering the displays; a display of the same size under another name (a
    renamed driver) counts, but never the first one (the laptop's own screen)."""
    for i, info in enumerate(infos):
        if tuple(info[:3]) == tuple(remembered[:3]):
            return i
    for i, info in enumerate(infos):
        if i > 0 and tuple(info[1:3]) == tuple(remembered[1:3]):
            return i
    return None


def find_display(infos, display, taken=()):
    """Index in `infos` of a display named by the setting: an index, or a name (exact, then ignoring case), skipping
    the indexes in `taken` (two projectors of the same model have the same name)."""
    if display is None:
        return None
    if isinstance(display, int) and not isinstance(display, bool):
        return display if 0 <= display < len(infos) and display not in taken else None
    for i, info in enumerate(infos):
        if info[0] == display and i not in taken:
            return i
    low = str(display).lower()
    for i, info in enumerate(infos):
        if str(info[0]).lower() == low and i not in taken:
            return i
    return None


def assign_displays(infos, wants, reserved=()):
    """Which display each window is on: `wants` = [(remembered (name, w, h, x, y) or None, the setting's display)].
    Returns [index or None], never one display twice and never one in `reserved` (the main window's). In order: the
    very same display (name, size and place); the same name and size, nearest place first (Windows renumbers and moves
    displays when one is plugged in); for a window that has not been placed yet, the setting's index or name."""
    taken, out = set(reserved), [None] * len(wants)
    for k, (rem, _spec) in enumerate(wants):
        if rem:
            for i, info in enumerate(infos):
                if i not in taken and tuple(info) == tuple(rem):
                    out[k] = i
                    taken.add(i)
                    break
    for k, (rem, _spec) in enumerate(wants):
        if out[k] is None and rem:
            cands = [i for i, info in enumerate(infos) if i not in taken and tuple(info[:3]) == tuple(rem[:3])]
            if cands:
                i = min(cands, key=lambda j: abs(infos[j][3] - rem[3]) + abs(infos[j][4] - rem[4]))
                out[k] = i
                taken.add(i)
    for k, (rem, spec) in enumerate(wants):
        if out[k] is None and not rem:
            i = find_display(infos, spec, taken)
            if i is not None:
                out[k] = i
                taken.add(i)
    return out


def display_action(before, after, find):
    """("park", None) when the display `find` locates went away, ("restore", info) when it came back, ("move", info)
    when it is still there but sits elsewhere or has another size, else ("none", None)."""
    was, now = find(before), find(after)
    return _action(before, after, was, now)


def _action(before, after, was, now):
    if was is not None and now is None:
        return "park", None
    if was is None and now is not None:
        return "restore", after[now]
    if was is not None and now is not None and tuple(before[was]) != tuple(after[now]):
        return "move", after[now]
    return "none", None


def plan_extras(specs, infos, hidden=False, reserved=(), numbers=None):
    """Where each extra output window opens (specs = the setting's entries 1..): [{fullscreen, size, pos, parked,
    remembered}]. A full screen output with no display named goes to the display with its own number (output 2 on
    display 1, output 3 on display 2); one whose display is not connected opens parked (iconified) and comes up when
    the display appears. A hidden run (tests) is an ordinary hidden window, never full screen. `numbers` are the
    outputs' own indexes when only some of them are planned (default 1, 2, ...)."""
    numbers = list(numbers) if numbers is not None else [k + 1 for k in range(len(specs))]
    wants = []
    for k, spec in enumerate(specs):
        want = spec.get("display")
        if spec.get("mode") == "fullscreen" and want is None:
            want = numbers[k]
        wants.append((None, want))
    where = assign_displays(infos, wants, reserved)
    out = []
    for spec, i in zip(specs, where):
        size = tuple(spec["size"]) if spec.get("size") else DEFAULT_WINDOW
        if hidden:
            out.append(dict(fullscreen=False, size=size, pos=None, parked=False, remembered=None))
        elif spec.get("mode") == "fullscreen":
            if i is None:
                out.append(dict(fullscreen=True, size=size, pos=None, parked=True, remembered=None))
            else:
                name, w, h, x, y = infos[i]
                out.append(dict(fullscreen=True, size=(w, h), pos=(x, y), parked=False, remembered=tuple(infos[i])))
        else:
            pos = (infos[i][3] + 60, infos[i][4] + 60) if i is not None else None
            out.append(dict(fullscreen=False, size=size, pos=pos, parked=False, remembered=None))
    return out


class Parking:
    """One full screen extra window's display: (name, w, h, x, y) once it has been placed, the setting's index or
    name before that."""

    def __init__(self, remembered, display, parked=False):
        self.remembered = tuple(remembered) if remembered else None
        self.display, self.parked = display, bool(parked)


def parking_actions(before, after, parkings, reserved_before=(), reserved_after=()):
    """For a new display list: one (action, info) per window (see display_action), the windows' states updated. The
    displays are assigned jointly (assign_displays), so each window parks and returns on its own and two windows never
    claim one display."""
    wants = [(p.remembered, p.display) for p in parkings]
    b = assign_displays(before, wants, reserved_before)
    a = assign_displays(after, wants, reserved_after)
    acts = []
    for p, i, j in zip(parkings, b, a):
        action, info = _action(before, after, i, j)
        if action == "park":
            p.parked = True
        elif action in ("restore", "move"):
            p.parked = False
            p.remembered = tuple(info)
        acts.append((action, info))
    return acts
