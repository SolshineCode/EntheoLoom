"""Made-up music for a loop: exact, and the same again after every bar. What a look does with it lies on the beat grid for good."""
import math


def signals(beat, energy=1.0, calm=False):
    """What the looks listen to, 0..1 each, at a moment counted in beats: a kick on every beat, a snare on the second and fourth, a bass
    that breathes with the bar. `energy` scales it all. calm: the kick swells up to the beat and ebbs away instead of striking, and the snare is left out."""
    b = beat % 4.0
    kick = math.exp(-(b % 1.0) / 0.22)
    hit = (b - 1.0) % 2.0
    snare = math.exp(-hit / 0.16) if hit < 1.0 else 0.0
    if calm:
        x = (b + 0.5) % 1.0 - 0.5                                         # -0.5 .. 0.5 round the beat
        kick, snare = math.exp(-(x / (0.17 if x < 0 else 0.26)) ** 2), 0.0
    low = min(1.0, 0.30 + 0.70 * kick)
    level = 0.55 + 0.20 * math.cos(math.tau * b / 4.0) + 0.15 * kick
    return {k: max(0.0, min(1.0, v * energy)) for k, v in dict(kick=kick, snare=snare, low=low, level=level).items()}


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def rise(beat, beats, up=(1.0, 5.0), down=(11.0, 15.0)):
    """0 flat .. 1 right out: comes up between the beats `up`, sinks between `down`, counted for a loop of 16 and stretched to `beats`."""
    b = (beat % beats) * 16.0 / beats
    return smooth((b - up[0]) / (up[1] - up[0])) * (1.0 - smooth((b - down[0]) / (down[1] - down[0])))
