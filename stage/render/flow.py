"""The flow behind `liquid`, `smoke`, `ripples` and `apart` (stage.flow says what their controls do; stage.render.flow_glsl holds the
shaders and names the methods).

`Flow` belongs to a Compositor. Each playing scene has one instance in the compositor's state store, so several layers may run their
own, and a relaunched one starts afresh. Its textures are small: stage.flow.TIERS holds the sizes.

If the graphics card cannot draw into half-float textures, the resting picture is shown still, and stats()["flow"]["issue"] says why."""
import math
import time

import moderngl

from .. import flow as _fl
from . import flow_glsl as _g

UNITS = dict(src=0, aux=1, aux2=2, aux3=3)
PASSES = dict(vel=_g.VEL, div=_g.DIV, pressure=_g.PRESSURE, free=_g.FREE, base=_g.BASE, ink_liquid=_g.INK_LIQUID, ink_smoke=_g.INK_SMOKE,
              light_liquid=_g.LIGHT_LIQUID, light_smoke=_g.LIGHT_SMOKE, blur=_g.BLUR, copy=_g.COPY, wave=_g.WAVE, slope=_g.SLOPE, carried=_g.CARRIED, pieces=_g.PIECES)
RESET_GAP_S = 0.5                    # a scene not drawn for this long starts afresh


class Buffers:
    """Named textures with their framebuffers; pairs are swapped by name."""

    def __init__(self, ctx, created):
        self.ctx, self.created, self.tex, self.fbo, self.nbytes = ctx, created, {}, {}, 0

    def add(self, name, size, comps, dtype):
        t = self.ctx.texture(size, comps, dtype=dtype)
        t.repeat_x = t.repeat_y = False
        t.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.tex[name] = t
        self.fbo[name] = self.ctx.framebuffer([t])
        self.fbo[name].clear(0.0, 0.0, 0.0, 0.0)
        self.created["flow"] += 2
        self.nbytes += size[0] * size[1] * comps * (1 if dtype == "f1" else 2 if dtype == "f2" else 4)

    def swap(self, a, b):
        self.tex[a], self.tex[b] = self.tex[b], self.tex[a]
        self.fbo[a], self.fbo[b] = self.fbo[b], self.fbo[a]

    def release(self):
        for o in list(self.fbo.values()) + list(self.tex.values()):
            o.release()
        self.tex, self.fbo, self.nbytes = {}, {}, 0


def _cells(rows, aspect):
    return max(8, int(round(rows * aspect / 2.0)) * 2), max(8, int(rows))


def _hue(where, turn):
    """The colour a place gives: low notes violet, then pink and amber, high ones turquoise and blue."""
    w = min(max(float(where), 0.0), 1.0)
    return (0.16 + 0.74 * w + 0.045 * turn) % 1.0


class Instance:
    """One playing scene: its fields, its clock and the hits at work."""

    def __init__(self, kind, tier):
        self.kind, self.tier, self.buf, self.key = kind, tier, None, None
        self.hits, self.time, self.gov, self.wall, self.seen = _fl.Hits(), 0.0, None, None, 0.0
        self.finger = None
        self.wild, self.last, self.shown = 0.0, None, False          # how much is going on; the last picture shown, kept only then
        self.rest, self.cells, self.clock = 0.0, None, None          # how long nothing has happened; the pieces; the water's steps
        self.drops, self.rain_t, self.rain_n = [], 0.0, 0             # [place, size, age] of what fell into it

    def glide(self, where, x, y, asp, dt):
        """Where the stream comes from, and its colour's place: it slides there like a finger, it does not jump."""
        now, k = (where, x, y), 1.0 - math.exp(-dt / 0.2)
        self.finger = now if self.finger is None else tuple(a + (b - a) * k for a, b in zip(self.finger, now))
        return _fl.place(*self.finger, asp), self.finger[0]

    def nbytes(self):
        return sum(b.nbytes for b in (self.buf, self.last) if b is not None)

    def release(self):
        if self.last is not None:
            self.last.release()
            self.last, self.shown = None, False
        if self.buf is not None:
            self.buf.release()
            self.buf = None


class Flow:
    def __init__(self, ctx, created, lean=False, fps_cap=None, wall=time.monotonic):
        self.ctx, self.created, self.lean, self.wall = ctx, created, bool(lean), wall
        self.target = 1.0 / float(fps_cap or 30)
        self.progs, self.vaos, self.uni = {}, {}, {}
        self.issue, self.live, self.passes, self.full = None, [], 0, 0
        self.watch = False                                # step down when pictures come late: only a live show in Lean Mode (stage.app)
        from . import shaders as _sh
        for name, body in PASSES.items():
            try:
                p = ctx.program(vertex_shader=_sh.VERTEX, fragment_shader=_sh.fragment(body))
            except moderngl.Error as e:
                raise RuntimeError(f"stage.render: shader 'flow_{name}' failed to compile:\n{e}") from None
            self.progs[name], self.vaos[name], self.uni[name] = p, ctx.vertex_array(p, []), {}
            created["program"] += 2
            for n, unit in UNITS.items():
                u = p.get(n, None)
                if u is not None:
                    u.value = unit
        try:                                              # the pieces of `apart`: one instanced draw, no vertex buffer
            self.shards = ctx.program(vertex_shader=_g.PIECES_VERTEX, fragment_shader=_g.PIECES_FRAGMENT)
        except moderngl.Error as e:
            raise RuntimeError(f"stage.render: shader 'flow_shards' failed to compile:\n{e}") from None
        self.shard_vao = ctx.vertex_array(self.shards, [])
        created["program"] += 2
        for n, unit in (("src", 0), ("aux", 1)):
            u = self.shards.get(n, None)
            if u is not None:
                u.value = unit
        self.dtype = self._half_floats()

    def _half_floats(self):
        """The texture kind the fields use, or None (and `issue`) when none can be drawn into."""
        why = "no floating point pictures"
        for dt in ("f2", "f4"):
            b = Buffers(self.ctx, self.created)
            try:
                b.add("try", (8, 8), 4, dt)
                return dt
            except Exception as ex:                                                  # noqa: BLE001
                why = " ".join(str(ex).split())[:160] or why
            finally:
                b.release()
        self.issue = "the flow stands still: this graphics card cannot draw into half-float pictures (%s)" % why
        return None

    # ---- passes
    def run(self, prog, fbo, texs, **uniforms):
        p, known = self.progs[prog], self.uni[prog]
        for k, v in uniforms.items():
            u = known.get(k)
            if u is None:
                u = known[k] = [p.get(k, None), None]
            if u[0] is not None and u[1] != v:                # (most stay as they are from pass to pass: that saves the processor time)
                u[0].value = u[1] = v
        fbo.use()
        for i, t in enumerate(texs):
            if t is not None:
                t.use(i)
        self.vaos[prog].render(moderngl.TRIANGLES, vertices=3)
        self.passes += 1

    # ---- instances
    def instance(self, st, kind, size, dt, now):
        """The instance kept in the state dict `st`, made or made anew when it has to be. `now` is this output's clock in
        seconds of show. None: enough of them run already."""
        inst = st.get("flow")
        if inst is not None and (inst.kind != kind or now - inst.seen > RESET_GAP_S + dt):
            inst.release()
            inst = None
            st.pop("flow")
        self.live = [i for i in self.live if i.buf is not None and i is not inst]
        if inst is None:
            tier = _fl.tier_for(self.lean, size[1], len(self.live))
            if tier is None:
                self.full += 1
                return None
            inst = st["flow"] = Instance(kind, tier)
            if self.watch:
                inst.gov = _fl.Governor(self.target, tier)
        if inst.gov is not None:
            w = self.wall()
            if inst.wall is not None:
                inst.tier = inst.gov.frame(w - inst.wall)
            inst.wall = w
        inst.seen = now
        self.live.append(inst)
        return inst

    # ---- liquid and smoke
    def _fields(self, inst, size, sym):
        """Make the textures for the tier and the picture's shape; what was there is carried over when a tier changes."""
        t = _fl.TIERS[inst.tier]
        asp = size[0] / float(size[1])
        key = (inst.tier, size)
        if inst.key == key:
            return asp
        old, b, dt = inst.buf, Buffers(self.ctx, self.created), self.dtype or "f1"
        ink = _cells(min(t.dye_rows, max(size[1], 90)), asp)
        vel = _cells(min(t.vel_rows, ink[1]), asp)
        for n, s, c in (("V", vel, 2), ("P", vel, 4), ("D", ink, 4), ("L", _cells(t.light_rows, asp), 4)):
            fine = "f4" if n == "D" and inst.tier < 2 and inst.kind == "liquid" and dt == "f2" else dt     # half floats show as grain in the gloss
            b.add(n + "0", s, c, fine)
            b.add(n + "1", s, c, fine)
        b.add("B", _cells(270, asp), 4, dt)
        inst.buf, inst.key = b, key
        self.run("base", b.fbo["B"], (), asp=asp, sym=sym, seed=0.0, low=1.0 if self.dtype is not None else 0.5, kind=0.0 if inst.kind == "liquid" else 1.0)
        for n in ("V0", "P0", "D0", "L0"):
            src = old.tex[n] if old is not None else b.tex["B"] if n == "D0" else None
            if src is not None:
                self.run("copy", b.fbo[n], (src,))
        if old is not None:
            old.release()
        else:
            self._light(inst, asp)
        return asp

    @staticmethod
    def _pack(evs, share, near=0.17, more=0.20):
        """The hits at work as the shaders take them."""
        ev, evp = [], []
        for e in evs:
            ev.append((e.pos[0], e.pos[1], e.push * share, near + more * min(e.size, 1.0)))
            evp.append((e.angle, float(e.petals), _hue(e.hue, e.n % 3), e.swell * share))
        pad = _fl.MAX_EVENTS - len(ev)
        return dict(n_ev=len(ev), ev=ev + [(0.0, 0.0, 0.0, 1.0)] * pad, evp=evp + [(0.0, 3.0, 0.0, 0.0)] * pad)

    def _solve(self, inst, asp, sym, dt, ev, drag, confine, stir, buoy):
        """One step of the flow: carry and push the velocity, then take its divergence out."""
        b, t = inst.buf, _fl.TIERS[inst.tier]
        grid = tuple(float(x) for x in b.tex["V0"].size)
        self.run("vel", b.fbo["V1"], (b.tex["V0"], b.tex["P0"], b.tex.get("L0")), asp=asp, sym=sym, grid=grid, dt=dt, drag=drag,
                 confine=confine, stir=stir, time=inst.time, buoy=buoy, **ev)
        b.swap("V0", "V1")
        self.run("div", b.fbo["P1"], (b.tex["V0"], b.tex["P0"]), asp=asp, sym=sym, grid=grid, dt=dt, n_ev=ev["n_ev"], ev=ev["ev"], evp=ev["evp"])
        b.swap("P0", "P1")
        for _ in range(t.rounds):
            self.run("pressure", b.fbo["P1"], (b.tex["P0"],), grid=grid)
            b.swap("P0", "P1")
        self.run("free", b.fbo["V1"], (b.tex["V0"], b.tex["P0"]), grid=grid, smooth_k=1.0 - math.exp(-6.0 * dt))
        b.swap("V0", "V1")

    def _light(self, inst, asp):
        b = inst.buf
        self.run("light_" + inst.kind, b.fbo["L0"], (b.tex["D0"],), asp=asp)
        w, h = b.tex["L0"].size
        for d in ((1.0 / w, 0.0), (0.0, 1.0 / h)):
            self.run("blur", b.fbo["L1"], (b.tex["L0"],), dir=d)
            b.swap("L0", "L1")

    def ink(self, st, kind, vals, size, dt, now, advance=True):
        """Move `liquid` or `smoke` on by dt seconds. Returns (ink, light, velocity texture, the picture's uniforms), or None."""
        inst = self.instance(st, kind, size, dt, now)
        if inst is None:
            return None
        sym = float(vals["symmetry"]) if vals["symmetry"] > 1.5 else 0.0
        asp = self._fields(inst, size, sym)
        b = inst.buf
        if self.dtype is not None and advance:
            pos = _fl.fold(_fl.place(vals["where"], vals["x"], vals["y"], asp), sym)
            evs = inst.hits.step(vals["hit"], vals["strength"], pos, dt, hue=vals["where"])
            pos, slid = inst.glide(vals["where"], vals["x"], vals["y"], asp, dt)
            pos = _fl.fold(pos, sym)
            n, step = _fl.steps(dt)
            inst.rest = 0.0 if evs or vals["stream"] > 0.0 else inst.rest + dt
            awake = math.exp(-inst.rest / 1.5)                    # swirls are kept sharp while it is played, and fade in silence
            stream, settle, smoke = vals["stream"], vals["settle"], kind == "smoke"
            ang = math.atan2(-pos[1], -pos[0]) + 0.6 if math.hypot(*pos) > 0.12 else math.pi / 2       # past the middle, or up
            ang += 0.35 * math.sin(inst.time * 0.9)
            for _ in range(n):
                inst.time += step
                few = 1.0 / (1.0 + 0.08 * sym)                    # a mandala shows every hit many times: each is smaller, or it would flicker
                ev = self._pack(evs, 1.0 / n, near=0.17 * few, more=0.20 * few)
                ev.update(jet=(pos[0], pos[1], 12.0 * stream * math.cos(ang), 12.0 * stream * math.sin(ang)),
                          jet_width=0.13 * few, jet_hue=_hue(slid, 2.0 * math.sin(0.3 * inst.time)))
                self._solve(inst, asp, sym, step, ev, drag=0.30 + 2.6 * settle * settle, confine=(7.0 if smoke else 3.0) * (0.05 + vals["stir"] + 0.4 * awake),
                            stir=0.015 + 1.0 * vals["stir"] ** 1.5 / (1.0 + 0.3 * inst.hits.tired), buoy=0.10 + 0.20 * awake if smoke else 0.0)
                self.run("ink_" + kind, b.fbo["D1"], (b.tex["D0"], b.tex["V0"], b.tex["B"]), asp=asp, sym=sym, dt=step, time=inst.time,
                         size=tuple(float(x) for x in b.tex["D0"].size), rest=0.05 + 0.5 * settle * settle, stream_ink=stream,
                         grid=tuple(float(x) for x in b.tex["V0"].size),
                         sharp=float(_fl.TIERS[inst.tier].sharp), **ev)
                b.swap("D0", "D1")
            if n:
                self._light(inst, asp)
        return b.tex["D0"], b.tex["L0"], b.tex["V0"], dict(ink_size=tuple(float(x) for x in b.tex["D0"].size), cheap=1.0 if inst.tier >= 3 else 0.0)

    # ---- the long exposure
    def hold(self, inst, vals, dt, advance=True):
        """How much of the last picture stays in this one (0 while it is played calmly)."""
        if inst.kind == "smoke":                              # soft as it is: it never came near the limit
            return 0.0
        if advance:
            to = _fl.wildness(inst.hits.tired, vals["stream"], vals["stir"])
            if inst.kind == "ripples":                        # a fine picture swims to and fro under every ring: moving water is always a little soft
                to = max(1.6 * to, max(0.92 * math.exp(-0.3 * inst.rest * _fl.wave_loss(vals["settle"])) - 0.02, 0.0), 1.6 * max(vals["stream"], vals["stir"]))
            elif inst.kind == "apart":                        # splinters flicker sooner than ink does
                to = _fl.wildness(1.7 * inst.hits.tired, vals["stream"], vals["stir"])
            inst.wild += (to - inst.wild) * (1.0 - math.exp(-dt / (0.1 if to > inst.wild else 0.25)))
            if to <= 0.0 and inst.wild < 0.02:
                inst.wild = 0.0
        if inst.wild <= 0.0:
            inst.shown = False
            return 0.0
        return math.exp(-dt / (_fl.HOLD_S * inst.wild)) if inst.shown else 0.0

    def keep(self, inst, tex, size, dtype):
        """Keep the picture just drawn for the next one's long exposure."""
        if inst.wild <= 0.0:
            return
        if inst.last is None or inst.last.tex["last"].size != tuple(size):
            if inst.last is not None:
                inst.last.release()
            inst.last = Buffers(self.ctx, self.created)
            inst.last.add("last", tuple(size), 4, dtype)
        self.run("copy", inst.last.fbo["last"], (tex,))        # (copy_framebuffer made the processor wait 1.4 ms here)
        t = inst.last.tex["last"]
        t.build_mipmaps(0, 6)
        t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        inst.shown = True

    # ---- ripples and apart: they bend the picture under them
    def bend(self, st, kind, vals, src, scratch, size, dt, now, advance=True):
        """Move `ripples` or `apart` on by dt seconds. Returns (texture for the effect's pass, its uniforms), or None when everything is
        at rest (the picture then passes untouched, bit for bit) or there is no room. `src`: the picture; `scratch`: a framebuffer
        of the picture's size the pieces may be drawn into, with its texture."""
        if self.dtype is None:
            return None
        inst = self.instance(st, kind, size, dt, now)
        if inst is None:
            return None
        asp = size[0] / float(size[1])
        if advance:
            pos = _fl.place(vals["where"], vals["x"], vals["y"], asp)
            before = inst.hits.count
            evs = inst.hits.step(vals["hit"], vals["strength"], pos, dt, hue=vals["where"])
            if inst.hits.count > before:
                size, last = min(evs[-1].size, 1.0), inst.drops[-1] if inst.drops else None
                if last is not None and last[2] < _fl.DROP_GAP_S:
                    last[1] = min(last[1] + 0.3 * size, 1.0)      # a roll: more would only be noise on the water, and flicker
                else:
                    inst.drops.append([pos, size, 0.0])
            busy = bool(evs) or vals["stream"] > 0.0 or vals["stir"] > 0.0
            inst.rest = 0.0 if busy else inst.rest + dt
            if inst.rest > (_fl.ripples_rest(vals["settle"]) if kind == "ripples" else _fl.apart_rest(vals["settle"])):
                if inst.buf is not None:
                    inst.release()                            # everything is home: nothing to draw, nothing to keep
                    inst.key = None
                return None
            if inst.key is None and not busy:
                return None
            pos = inst.glide(vals["where"], vals["x"], vals["y"], asp, dt)[0]
            (self._ripple if kind == "ripples" else self._part)(inst, vals, size, asp, pos, evs, dt)
        if inst.buf is None:
            return None
        if kind == "ripples":
            return inst.buf.tex["N"], dict(grid=tuple(float(x) for x in inst.buf.tex["N"].size), rich=0.0 if self.lean else 1.0,
                                             calm=1.0 / (1.0 + 1.3 * inst.hits.tired + 1.0 * (vals["stream"] + vals["stir"])))
        if inst.cells is None:
            return inst.buf.tex["C0"], dict(melting=1.0, grid=tuple(float(x) for x in inst.buf.tex["C0"].size))
        self._shards(inst, vals, src, scratch[0], size, asp)
        return scratch[1], dict(melting=0.0)

    def _ripple(self, inst, vals, size, asp, pos, _evs, dt):
        grid = _cells(_fl.TIERS[inst.tier].wave_rows, asp)
        if inst.key != (inst.tier, size):
            old, b = inst.buf, Buffers(self.ctx, self.created)
            for n in ("W0", "W1"):
                b.add(n, grid, 2, "f4")                       # small, and a slow wave's step is finer than a half float
            b.add("N", grid, 4, self.dtype)
            if old is not None:
                self.run("copy", b.fbo["W0"], (old.tex["W0"],))
                old.release()
            inst.buf, inst.key = b, (inst.tier, size)
            inst.clock = _fl.FixedClock(_fl.wave_step(grid[1]))
        b, step = inst.buf, inst.clock.step
        n, between = inst.clock.add(dt)
        inst.rain_t += dt * vals["stir"] * 7.0
        if inst.rain_t >= 1.0:                                # `stir`: rain, a drop here and there, the same every time
            inst.rain_t -= math.floor(inst.rain_t)
            inst.rain_n += 1
            x, y = (inst.rain_n * 0.754877666) % 1.0, (inst.rain_n * 0.569840291) % 1.0
            inst.drops.append([((2 * x - 1) * asp, 2 * y - 1), 0.15 + 0.35 * vals["stir"], 0.0])
        g = tuple(float(x) for x in grid)
        k2 = (_fl.WAVE_SPEED * step * grid[1] / 2.0) ** 2
        keep = math.exp(-_fl.wave_loss(vals["settle"]) * step)
        for k in range(n):
            inst.time += step
            inst.drops = [d for d in inst.drops if d[2] < _fl.DROP_S][-_fl.MAX_EVENTS:]
            ev = [(p[0], p[1], s * _fl.drop_push(age) * step * step, 0.12 + 0.06 * s) for p, s, age in inst.drops]
            for d in inst.drops:
                d[2] += step
            m = len(ev)
            ev += [(0.0, 0.0, 0.0, 1.0)] * (_fl.MAX_EVENTS - m)
            dip = 30.0 * vals["stream"] * math.sin(math.tau * 1.3 * inst.time) * step * step
            self.run("wave", b.fbo["W1"], (b.tex["W0"],), asp=asp, grid=g, k2=k2, keep=keep, shore=math.exp(-14.0 * step), dip=dip, n_ev=m, ev=ev,
                     jet=(pos[0], pos[1], 0.0, 0.0))
            b.swap("W0", "W1")
        self.run("slope", b.fbo["N"], (b.tex["W0"],), grid=g, between=between)

    def _part(self, inst, vals, size, asp, pos, evs, dt):
        t = _fl.TIERS[inst.tier]
        rows = int(vals["pieces"])
        rows = 0 if rows < 2 else max(2, min(rows, int(_fl.PIECES_MAX * t.pieces)))
        cells = None if rows == 0 else (max(2, int(round(rows * asp))), rows)
        key = (inst.tier, size, cells)
        if inst.key != key:
            old, b = inst.buf, Buffers(self.ctx, self.created)
            vel = _cells(max(36, t.vel_rows // 2), asp)
            for k in "01":
                b.add("V" + k, vel, 2, self.dtype)
                b.add("P" + k, vel, 4, self.dtype)
                b.add("C" + k, cells or _cells(min(t.vel_rows * 2, 216), asp), 4, "f4")
            if old is not None:
                for n in ("V0", "P0") + (("C0",) if (cells is None) == (inst.cells is None) else ()):
                    self.run("copy", b.fbo[n], (old.tex[n],))
                old.release()
            if cells is not None:
                for k in "01":
                    b.tex["C" + k].filter = (moderngl.NEAREST, moderngl.NEAREST)
            inst.buf, inst.key, inst.cells = b, key, cells
        b = inst.buf
        n, step = _fl.steps(dt)
        ang = math.atan2(-pos[1], -pos[0]) + 0.6 if math.hypot(*pos) > 0.12 else math.pi / 2
        melt = 1.0 if cells is None else 0.0
        jet = 10.0 * vals["stream"] * (1.0 - 0.45 * melt)
        pull = _fl.apart_pull(vals["settle"]) * (1.0 - 0.45 * melt) * (0.3 + 0.7 * min(inst.rest / 0.6, 1.0))     # hits keep it apart
        for _ in range(n):
            inst.time += step
            ev = self._pack(evs, (1.0 + 1.6 * melt) / n, near=0.35, more=0.65)
            if not melt:                                          # pieces get going over a fifth of a second, not all in one blow
                ev["ev"] = [(x, y, 0.25 * z + 0.75 * p[3], w) for (x, y, z, w), p in zip(ev["ev"], ev["evp"])]
            ev["evp"] = [(a, p, h, 0.35 * s) for a, p, h, s in ev["evp"]]
            ev.update(jet=(pos[0], pos[1], jet * math.cos(ang), jet * math.sin(ang)))
            self._solve(inst, asp, 0.0, step, ev, drag=_fl.apart_drag(vals["settle"]), confine=2.0, stir=(1.6 - 0.8 * melt) * vals["stir"], buoy=0.0)
            if inst.cells is None:
                self.run("carried", b.fbo["C1"], (b.tex["C0"], b.tex["V0"]), asp=asp, dt=step, home=pull)
            else:
                self.run("pieces", b.fbo["C1"], (b.tex["C0"], b.tex["V0"]), asp=asp, dt=step, pull=pull,
                         cells=tuple(float(x) for x in inst.cells), **ev)
            b.swap("C0", "C1")

    def _shards(self, inst, vals, src, fbo, size, asp):
        """Every piece where it is now, turned and lit, into `fbo`."""
        p, h = self.shards, vals["color"]
        rim = [0.75 * min(max(abs(((h + k) % 1.0) * 6.0 - 3.0) - 1.0, 0.0), 1.0) for k in (0.0, 2.0 / 3.0, 1.0 / 3.0)]
        for k, v in (("cells", tuple(float(x) for x in inst.cells)), ("aspect", asp), ("depth", vals["thickness"]), ("rim", tuple(rim))):
            u = p.get(k, None)
            if u is not None:
                u.value = v
        fbo.clear(0.0, 0.0, 0.0, 0.0)
        fbo.use()
        src.use(0)
        inst.buf.tex["C0"].use(1)
        ctx = self.ctx
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        try:
            self.shard_vao.render(moderngl.TRIANGLES, vertices=3, instances=inst.cells[0] * inst.cells[1] * 2)
        finally:
            ctx.disable(moderngl.BLEND)
            ctx.blend_func = moderngl.DEFAULT_BLENDING
        self.passes += 1

    # ---- telling people
    def nbytes(self):
        return sum(i.nbytes() for i in self.live)

    def stats(self):
        return dict(live=[dict(kind=i.kind, tier=_fl.TIERS[i.tier].name, bytes=i.nbytes()) for i in self.live if i.buf is not None],
                    issue=self.issue, refused=self.full)

    def release(self):
        for i in self.live:
            i.release()
        for v in self.vaos.values():
            v.release()
        for p in self.progs.values():
            p.release()
        if self.progs:
            self.shard_vao.release()
            self.shards.release()
        self.live, self.progs, self.vaos = [], {}, {}
