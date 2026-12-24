"""A transition of blocks that turn in their places, for a clip with transparency: stone comes in one slow wave across the picture, rests while the scene behind it changes, and turns away in a second
wave. Many small blocks that fly over a picture make every point of it flicker; here every point changes once on the way in and once on the way out:

- a block shows its narrow side first, then turns its front to us, always within its own bounds: what it has covered stays covered until it leaves
- its side has nearly the light of the stone that will stand there, so turning is no change of light; there are no dark edges and no bright rims
- nothing follows the beat, and the stone itself stands still

`picture(stone, phase, seconds)` gives uint8 (h, w, 4), straight alpha, rows from the top. stone: the wall as it stands, uint8 (h, w, 3). Pure numpy."""
import functools
import math

import numpy as np

TAKES = 1.0                    # seconds one block takes to turn
REST = 1.5                     # seconds the wall stands whole
OWN = 0.4                      # seconds by which a block's own moment may differ from its neighbours'
ACROSS = 20                    # blocks across the picture
THICK = 0.22                   # a block's side, in its width
NEAR = 0.035                   # of linear light: so little may a turning block differ from the finished stone; a tenth would count as a change


def cell(size):
    return size[0] / ACROSS


def _ease(k):
    k = np.clip(k, 0.0, 1.0)
    return k * k * (3 - 2 * k)


def _grid(size):
    """For every pixel: which block, and where in it (-1..1 from its middle, both ways)."""
    w, h = size
    c = cell(size)
    y0 = (h / 2) % c - c                                                  # a joint at half height, so that both edges cut the blocks alike
    x, y = np.arange(w) + 0.5, np.arange(h) + 0.5
    i, j = np.floor(x / c).astype(int), np.floor((y - y0) / c).astype(int)
    return i, j, 2 * (x / c - i) - 1, 2 * ((y - y0) / c - j) - 1, c


@functools.lru_cache(maxsize=2)
def _light(data, shape):
    """(the stone's linear light, for every pixel the mean of its block)."""
    h, w, _ = shape
    i, j, _, _, _ = _grid((w, h))
    lit = (np.frombuffer(data, np.uint8).reshape(shape).astype(np.float32) / 255.0) ** 2.2
    a, b = np.unique(j, return_index=True)[1], np.unique(i, return_index=True)[1]
    n = np.add.reduceat(np.add.reduceat(lit, a, 0), b, 1)
    many = np.diff(np.append(a, h))[:, None, None] * np.diff(np.append(b, w))[None, :, None]
    return lit, (n / many)[j - j.min()][:, i - i.min()]


def _moments(size, way, heart):
    """(in, out) 0..1 for every block: when its turn comes in the first wave and in the second."""
    i, j, _, _, c = _grid(size)
    x, y = (np.arange(i.max() + 1) + 0.5) * c / size[0], ((np.arange(j.max() - j.min() + 1) + 0.5) * c - (c - (size[1] / 2) % c) % c) / size[1]
    X, Y = np.meshgrid(x, y)
    if way == "ring":                                                     # from the heart outwards; the heart goes last
        d = np.hypot((X - heart[0]) * size[0] / size[1], Y - heart[1])
        d = d / d.max()
        return d, 1.0 - d
    d = 0.78 * X + 0.22 * Y + 0.10 * np.sin(math.pi * Y)                  # a slanted front, a little bowed
    d = (d - d.min()) / (d.max() - d.min())
    return d, d


def _there(size, phase, seconds, way, heart):
    """For every block (how far it is there: 0 not at all, 1 its front is turned to us; whether it turns about its level middle)."""
    t, half = phase * seconds, seconds / 2
    first, last = _moments(size, way, heart)
    rng = np.random.default_rng(5)
    own, lies = rng.random(first.shape), rng.random(first.shape) < 0.5    # each block has a moment of its own; some turn about their upright middle, some about the level one
    wave = half - REST / 2 - TAKES - OWN - 0.04                           # how long the front is on its way
    come, go = _ease((t - 0.02 - wave * first - OWN * own) / TAKES), _ease((t - half - REST / 2 - 0.02 - wave * last - OWN * own) / TAKES)
    return np.where(t < half, come, 1.0 - go), lies


def picture(stone, phase, seconds, way="front", heart=(0.5, 0.5)):
    """way: "front" from the left across, or "ring" from `heart` (0..1 of the picture, y down) outwards, which leaves from the edge inwards."""
    h, w = stone.shape[:2]
    i, j, u, v, c = _grid((w, h))
    j = j - j.min()
    k, lies = _there((w, h), phase, seconds, way, heart)
    rise, turn = np.clip(k / 0.25, 0, 1), np.clip((k - 0.25) / 0.75, 0, 1)
    angle = (1.0 - turn) * math.pi / 2
    front, side = np.cos(angle), THICK * np.sin(angle)
    wide = np.where(turn >= 1.0, 1.0, np.minimum(front + side, 1.0))      # half widths of what is covered; never more than its place
    tall = 0.90 * rise + 0.10 * _ease((turn - 0.80) / 0.20)               # the joints at its ends close last
    K = lambda a: a[j][:, i]      # noqa: E731                              per pixel
    px, L = 2.0 / c, K(lies)                                              # a pixel, in half blocks
    U, V = np.broadcast_to(u, (h, w)), np.broadcast_to(v[:, None], (h, w))
    across, along = np.where(L, V, U), np.where(L, U, V)                  # across the axis it turns about, and along it
    wide_, tall_, front_ = K(wide), K(tall), K(front)
    cover = np.where(wide_ >= 1.0, 1.0, np.clip((wide_ - np.abs(across)) / px + 0.5, 0, 1)) * np.where(tall_ >= 1.0, 1.0, np.clip((tall_ - np.abs(along)) / px + 0.5, 0, 1)) * (K(k) > 0)
    lit, mean = _light(stone.tobytes(), stone.shape)
    ahead = np.clip(across / np.maximum(front_, 1e-3), -1, 1)             # the front, foreshortened from the block's middle
    step = (ahead - across) * c / 2
    cols, rows = np.arange(w)[None, :], np.arange(h)[:, None]
    lit_at = lit[np.clip((rows + np.where(L, step, 0)).round().astype(int), 0, h - 1), np.clip((cols + np.where(L, 0, step)).round().astype(int), 0, w - 1)]
    mix = np.clip((front_ - np.abs(across)) / px + 0.5, 0, 1) * K(_ease((turn - 0.35) / 0.65))      # its pattern comes out of the mean as it turns to us
    c_ = np.clip(mean + (lit_at - mean) * mix[..., None], lit - NEAR, lit + NEAR)      # but never far from what will stand here: each point goes to its own light in one step
    rgb = (np.clip(c_, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)
    return np.dstack([rgb, (cover * 255 + 0.5).astype(np.uint8)])


FS = """#version 330
uniform sampler2D stone, mean, there; uniform vec3 grid; uniform float thick, near_; out vec4 o;      // grid: a block in pixels, where the rows begin, the picture's height
vec3 lin(vec3 c){ return pow(c, vec3(2.2)); }
float ease(float k){ k = clamp(k, 0.0, 1.0); return k * k * (3.0 - 2.0 * k); }
void main(){
  vec2 at = vec2(gl_FragCoord.x, grid.z - gl_FragCoord.y), p = (at - vec2(0.0, grid.y)) / grid.x; ivec2 b = ivec2(floor(p)); vec2 u = 2.0 * (p - vec2(b)) - 1.0;
  vec4 h = texelFetch(there, b, 0); bool lies = h.g > 0.5; float k = h.r, turn = clamp((k - 0.25) / 0.75, 0.0, 1.0), angle = (1.0 - turn) * 1.57079633, front = cos(angle), px = 2.0 / grid.x;
  float wide = turn >= 1.0 ? 1.0 : min(front + thick * sin(angle), 1.0), tall = 0.90 * clamp(k / 0.25, 0.0, 1.0) + 0.10 * ease((turn - 0.80) / 0.20), across = lies ? u.y : u.x, along = lies ? u.x : u.y;
  float cover = k <= 0.0 ? 0.0 : (wide >= 1.0 ? 1.0 : clamp((wide - abs(across)) / px + 0.5, 0.0, 1.0)) * (tall >= 1.0 ? 1.0 : clamp((tall - abs(along)) / px + 0.5, 0.0, 1.0));
  float step_ = (clamp(across / max(front, 1e-3), -1.0, 1.0) - across) * grid.x * 0.5; vec2 from = at + (lies ? vec2(0.0, step_) : vec2(step_, 0.0)), size = vec2(textureSize(stone, 0));
  vec3 own = lin(texelFetch(stone, ivec2(at), 0).rgb), seen = lin(texture(stone, clamp(from, vec2(0.5), size - 0.5) / size).rgb), m = texelFetch(mean, b, 0).rgb;
  vec3 c = clamp(mix(m, seen, clamp((front - abs(across)) / px + 0.5, 0.0, 1.0) * ease((turn - 0.35) / 0.65)), own - near_, own + near_);
  o = vec4(pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2)), cover);
}"""


class Drawer:
    """The same picture from the graphics card, for large sizes."""

    def __init__(self, ctx, stone):
        self.ctx, (h, w, _), self.stone = ctx, stone.shape, stone
        self.size = (w, h)
        i, j, _, _, c = _grid(self.size)
        self.y0 = (h / 2) % c - c + j.min() * c
        self.prog = ctx.program(vertex_shader="#version 330\nvoid main(){ vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0); gl_Position = vec4(p, 0.0, 1.0); }", fragment_shader=FS)
        self.vao = ctx.vertex_array(self.prog, [])
        self.wall = ctx.texture(self.size, 3, stone.tobytes(), alignment=1)
        _, mean = _light(stone.tobytes(), stone.shape)
        a, b = np.unique(j, return_index=True)[1], np.unique(i, return_index=True)[1]
        m = np.ascontiguousarray(mean[a][:, b].astype("f4"))
        self.mean = ctx.texture((len(b), len(a)), 3, m.tobytes(), dtype="f4")
        self.mean.filter = ctx.NEAREST, ctx.NEAREST
        self.k = ctx.texture((len(b), len(a)), 2, dtype="f4")
        self.out = ctx.texture(self.size, 4)
        self.fbo = ctx.framebuffer([self.out])

    def picture(self, phase, seconds, way="front", heart=(0.5, 0.5)):
        k, lies = _there(self.size, phase, seconds, way, heart)
        self.k.write(np.ascontiguousarray(np.stack([k, lies], -1).astype("f4")).tobytes())
        self.fbo.use()
        self.ctx.viewport = (0, 0, *self.size)
        self.ctx.disable(self.ctx.BLEND | self.ctx.DEPTH_TEST)
        for n, t in enumerate((self.wall, self.mean, self.k)):
            t.use(n)
        p = self.prog
        p["stone"].value, p["mean"].value, p["there"].value, p["grid"].value, p["thick"].value, p["near_"].value = 0, 1, 2, (cell(self.size), self.y0, float(self.size[1])), THICK, NEAR
        self.vao.render(vertices=3)
        return np.frombuffer(self.fbo.read(components=4), np.uint8).reshape(self.size[1], self.size[0], 4)[::-1]

    def release(self):
        for o in (self.vao, self.prog, self.wall, self.mean, self.k, self.fbo, self.out):
            o.release()
