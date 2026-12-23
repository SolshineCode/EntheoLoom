"""Who changed what, for the panel: the last few changes and who made them, as the live packet's `changes`.

The session log (stage.obs) keeps everything in a file; this keeps a handful in memory so that a person at the panel can see at a glance
"You: layer 2 opacity" or "Claude: cue column 3", also with the session log switched off. The names come from the same words as the log
(`obs.actor`): what a sender says about itself, never a guess.

Render thread only. A fader drag is one entry that is brought up to date. No free text is kept (the words of a text layer, a show's name).
"""
import collections

from stage import obs as _obs

KEEP = 6                               # entries in the packet (the panel keeps a longer list of its own)
MERGE_S = 1.5                          # the same control by the same hand within this time is one change
# not changes to the show: looking around, held keys, and the pilots' own housekeeping
SKIP = frozenset(("select", "nudge", "humanfly", "midi_learn", "copilot_next", "anchors", "isf_rescan", "batch"))
_WORDS = frozenset(("cmd", "path", "op", "kind", "unit", "type", "target", "blend", "side", "style", "adjust", "sync", "direction", "generator"))
_NUMBERS = frozenset(("value", "layer", "column", "deck", "index", "to", "on", "enabled", "bypass", "solo", "beats", "every_bars", "scene_bars", "pause", "resume"))


def brief(cmd):
    """The parts of a command that say what it does: addresses, switches and numbers, no free text."""
    out = {}
    for k, v in cmd.items():
        if k in _WORDS and isinstance(v, str):
            out[k] = v[:80]
        elif k in _NUMBERS and (isinstance(v, bool) or v is None or (isinstance(v, (int, float)) and v == v and abs(v) < 1e9)):
            out[k] = round(v, 3) if isinstance(v, float) else v
    return out


def by_words(source, who=None):
    """(`by`, `name`): `you` for a hand (panel, keyboard, MIDI, OSC), `ai` for an agent, the assistant or a pilot, `playlist` for the clip
    autopilot (no AI), `other` for a program that did not say. `name` says which one, in the words the panel shows."""
    a = _obs.actor(source, who)
    kind = a.get("kind")
    if kind == "human":
        return "you", a.get("via") or "panel"
    if kind == "mcp":
        name = a.get("client")
        if isinstance(name, dict):
            name = name.get("name")
        return "ai", str(name)[:32] if name else "agent"
    if kind == "assistant":
        return "ai", "assistant"
    if kind == "showpilot":
        return "ai", {"flight": "camera flight", "theme": "theme show"}.get(a.get("part"), "full show")
    if kind == "copilot":
        return "ai", "co-pilot"
    if kind == "autopilot":
        return "playlist", "autopilot"
    return "other", str(a.get("via") or "another program")[:32]


class Changes:
    def __init__(self, keep=KEEP):
        self._d = collections.deque(maxlen=keep)
        self._n = 0

    def note(self, source, who, cmd, ok, now):
        if not isinstance(cmd, dict) or not isinstance(cmd.get("cmd"), str) or cmd["cmd"] in SKIP or source in ("startup", "system"):
            return
        by, name = by_words(source, who)
        if by != "you" and cmd["cmd"] == "set" and name in ("full show", "camera flight"):
            return                                        # the small moves between scenes, many a second
        c = brief(cmd)
        key = (by, name, c["cmd"], c.get("path"), c.get("adjust"), bool(ok))
        if c["cmd"] in ("set", "bpm", "tap"):
            for e in self._d:                             # any of the kept ones: two hands may move two faders at once
                if e["key"] == key and now - e["t"] <= MERGE_S:
                    e["cmd"], e["t"] = c, now
                    return
        self._n += 1
        self._d.append(dict(key=key, n=self._n, by=by, name=name, cmd=c, ok=bool(ok), t=now))

    def packet(self, now):
        return [dict(n=e["n"], by=e["by"], name=e["name"], cmd=e["cmd"], ok=e["ok"], ago=round(max(0.0, now - e["t"]), 1)) for e in self._d]
