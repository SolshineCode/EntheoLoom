"""Time that closes: for a look that is to become a seamless loop (stage.bake.looks). A live show never uses it.

A look moves by its clock in three ways, and each has a way to end where it began without looking different on the way:

    a turn        sin(t * k), fract(x - t * k)      `rate` moves k to the nearest speed that makes whole turns in the loop
    a drift       noise(p + t * v)                  `drift` bends the straight way into a circle of the same length and speed
    a follower    eases after the music             nothing: with music that repeats, it repeats too, after one round nobody sees

`Clock` is a number like any other that also knows how long the loop is; 0, the live show, leaves every k and v exactly as it was."""
import math

TAU = 2.0 * math.pi


class Clock(float):
    """t, with `.loop`: how long the loop is in the same unit; 0 for a show that goes on."""
    loop = 0.0

    def __new__(cls, t, loop=0.0):
        self = super().__new__(cls, t)
        self.loop = float(loop)
        return self


def rate(t, k, unit=TAU):
    """k, or in a loop the nearest speed with whole turns of `unit`."""
    loop = getattr(t, "loop", 0.0)
    return k if loop <= 0 else round(k * loop / unit) * unit / loop


GLSL = """
uniform float loop_;           // how long the loop is on this look's clock; 0: a live show (stage.mapping.looptime)
float rate(float k, float unit){ return loop_ <= 0.0 ? k : floor(k * loop_ / unit + 0.5) * unit / loop_; }
float turns(float k){ return rate(k, 6.28318531); }
vec3 drift(vec3 v, float t){
  if (loop_ <= 0.0) return v * t;
  float s = length(v), a = t * 6.28318531 / loop_; if (s < 1e-7) return vec3(0.0);
  vec3 u = v / s, w = normalize(cross(u, abs(u.x) < 0.8 ? vec3(1.0, 0.3, 0.2) : vec3(0.2, 1.0, 0.3)));
  return s * loop_ / 6.28318531 * (u * sin(a) + w * (1.0 - cos(a)));
}
vec2 drift(vec2 v, float t){
  if (loop_ <= 0.0) return v * t;
  float a = t * 6.28318531 / loop_;
  return loop_ / 6.28318531 * (v * sin(a) + vec2(-v.y, v.x) * (1.0 - cos(a)));
}
"""
