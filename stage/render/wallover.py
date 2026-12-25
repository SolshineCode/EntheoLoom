"""The `blocks` transition over an ordinary picture (stage.walltrans, stage.mapping.blocks): the whole frame is one flat wall. Used when no measured room draws
it on the real walls. Made when the first such transition runs."""
import moderngl

from ..mapping import blocks as B
from ..mapping.room import State

COPY = """#version 330
uniform sampler2D scene, wall; out vec4 o;
void main(){ ivec2 p = ivec2(gl_FragCoord.xy); vec4 s = texelFetch(scene, p, 0), w = texelFetch(wall, p, 0); o = vec4(w.rgb + s.rgb * (1.0 - w.a), max(s.a, w.a)); }"""


class WallOver:
    def __init__(self, ctx, models_dir=None):
        self.ctx = ctx
        self.blocks = B.Blocks(ctx, models_dir)
        self.prog = ctx.program(vertex_shader=B._FULL, fragment_shader=COPY)
        self.vao = ctx.vertex_array(self.prog, [])
        self.prog["scene"].value, self.prog["wall"].value = 0, 1
        self.own, self.flat, self.ran = None, None, False

    def draw(self, scene, fbo, size, plan, dt, room=None):
        """`scene` with the wall over it, into `fbo`. room: the engine's stage.mapping.room.State; without one the plan's own numbers do."""
        if room is None:
            room = self.own = self.own or State()
            room.frame(plan.get("room") or {}, dt, level=1.0, wall=plan["wall"], sig=dict(level=(plan.get("audio") or {}).get("level", 0.0)))
        if self.flat is None or self.flat.size != tuple(size):
            self.flat = B.flat(tuple(size))
        made = room.wall or dict(values=room.values, model=room.model)
        v = dict(made["values"], room_seen=0.0)                             # seen from in front: there is no room to stand in
        s = B.settings(v, self.flat, room.t, room.dt, room.beat, model=made["model"], rays=2, run=plan["wall"])
        if not self.ran:
            self.ran = True
            self.blocks.flat()
        wall = self.blocks.draw(self.flat, tuple(size), s, scene, run=plan["wall"])
        fbo.use()
        self.ctx.viewport = (0, 0, *size)
        self.ctx.disable(moderngl.BLEND)
        scene.use(0)
        wall.use(1)
        self.vao.render(moderngl.TRIANGLES, vertices=3)

    def warm(self, size, room):
        """No transition runs, one may come: make what it needs."""
        self.flat = B.flat(tuple(size))
        self.blocks.warm(room, self.flat, tuple(size))

    def release(self):
        self.blocks.release()
        self.vao.release()
        self.prog.release()
