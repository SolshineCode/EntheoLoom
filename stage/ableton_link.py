"""Ableton Link in Stage: the switch, the saved setting, what the panel shows. Tempo, beat and bar are shared with other
programs on the same network (DJ software, Ableton Live, other visuals). The clock's side is in stage.clock.

    control = LinkControl(settings, clock)      the engine's; joins nothing, loads nothing
    control.start()                             the app's: from here on the switch works
    control.command({"cmd": "link", ...})       enabled: true | false     join or leave (saved)
                                                start_stop: true | false  follow the others' start and stop (saved)
                                                op: "toggle"              the switch, for a MIDI pad
                                                op: "bar1"                now is beat 1 for EVERYBODY in the session
    control.frame()                             once a frame, after the clock: notices when others come and go
    control.packet()                            the live packet's `link`

Off by default, because joining is seen by other people and a tempo change in Stage is a tempo change for all of them. While
it is off no library is loaded and no socket is open. Offline renders and tests never call start().

Who leads: MIDI clock while it ticks, then Link with others in the session, then Stage. What each tempo button does in a
session is written down in stage/DESIGN.md ("Ableton Link").
"""
from .clock import LinkBridge

KEY = "link"
FIELDS = ("enabled", "start_stop")
OPS = ("toggle", "bar1")
MISSING = "Not available: a package is missing. Install it with: pip install LinkPython-extern"
TEMPO_CMDS = frozenset(("bpm", "tap", "half", "double"))     # what changes everybody's tempo in a session


def defaults():
    return dict(enabled=False, start_stop=False)


def clean_settings(v):
    """The saved setting, complete. Anything but a plain true is off: a hand edited file never joins by accident."""
    return {k: isinstance(v, dict) and v.get(k) is True for k in FIELDS}


def others(n):
    return "1 other" if n == 1 else f"{n} others"


class LinkControl:
    """The engine's door to Ableton Link. Render thread, but `packet` and `config` may be read from any."""

    def __init__(self, settings, clock, bridge=LinkBridge, installed=LinkBridge.installed):
        self.settings, self.clock = settings, clock
        self.make_bridge, self.installed = bridge, installed
        self.bridge = None
        self.started = False
        self._have = True                        # is the library installed? Looked up when it is switched on, not every frame
        self._cfg = clean_settings(settings.get(KEY))
        self._run_only = {}                      # --link: for this run, the file is not changed
        self._seen = 0                           # the others in the session at the last frame
        self._notice = None

    def config(self):
        return dict(self._cfg, **self._run_only)

    def override(self, enabled):
        self._run_only["enabled"] = bool(enabled)
        self._apply()

    def start(self):
        self.started = True
        self._apply()

    def _apply(self):
        cfg = self.config()
        self._have = not cfg["enabled"] or bool(self.installed())
        if not (self.started and cfg["enabled"] and self._have):
            if self.bridge is not None:
                self.clock.attach_link(None)     # which switches the session off
            self._seen = 0
            return
        if self.bridge is None:
            self.bridge = self.make_bridge(self.clock.bpm)
        if self.bridge.error:
            self.bridge.request(False)           # after a failure: try again
        self.bridge.follow_start_stop(cfg["start_stop"])
        self.clock.attach_link(self.bridge)

    def command(self, c):
        """Checked as a whole: ValueError, and nothing changes, for anything wrong."""
        c = {k: v for k, v in c.items() if k not in ("cmd", "g", "target", "adjust")}
        if not c:
            raise ValueError("link: nothing to set")
        op = c.pop("op", None)
        if op is not None and (op not in OPS or c):
            raise ValueError("link: op must be toggle or bar1, and stands alone")
        for k, v in c.items():
            if k not in FIELDS:
                raise ValueError(f"link: unknown field {str(k)[:32]!r}")
            if not isinstance(v, bool):
                raise ValueError(f"link: {k} must be true or false")
        if op == "bar1":
            if not self.shared():
                raise ValueError("link: nobody else is in the session, or MIDI clock leads. RESYNC does it for Stage alone")
            return self.clock.resync_all()
        if op == "toggle":
            c = dict(enabled=not self.config()["enabled"])
        if c.get("enabled") and not self.installed():
            raise ValueError("Ableton Link: " + MISSING[0].lower() + MISSING[1:])
        self._cfg = dict(self._cfg, **c)
        if "enabled" in c:
            self._run_only.clear()               # said again by hand: the command line has had its turn
        self.settings.update(**{KEY: dict(self._cfg)})
        self._apply()

    def shared(self):
        """True while Stage follows a session with others in it: its tempo is then everybody's."""
        return self.clock.source == "link" and self._peers() > 0

    def alone(self):
        """True while Stage is the only one in its session, so that the tempo is still its own business."""
        return self.clock.source == "link" and self._peers() == 0

    def _peers(self):
        return self.clock.link_info()["peers"]

    def _reading(self):
        b = self.bridge
        return b.read() if b is not None and self.config()["enabled"] else None

    def _say(self, text):
        self._notice = dict(n=(self._notice or {}).get("n", 0) + 1, text="Ableton Link: " + text)

    def frame(self):
        if self.bridge is None or not self.config()["enabled"]:
            return
        r = self._reading()
        n = r.peers if r is not None else 0
        if n and not self._seen:
            self._say(f"in a session with {others(n)} at {r.bpm:.1f} BPM.")
        elif self._seen and not n:
            self._say(f"the others are gone. Stage carries on from the same beat at {self.clock.bpm:.1f} BPM.")
        self._seen = n

    def packet(self):
        cfg, r = self.config(), self._reading()
        src, info = self.clock.source, self.clock.link_info()
        out = dict(cfg, state="off", peers=0, tempo=None, in_time=False, nudge_ms=0, notice=self._notice,
                   leads=src if src != "internal" else "stage", text="Off. Nothing is sent and nothing is listened to.")
        if not cfg["enabled"]:
            return out
        if not self._have:
            return dict(out, state="missing", text=MISSING)
        if r is None:
            err = self.bridge.error if self.bridge is not None else ""
            return dict(out, state="error" if err else "starting",
                        text=f"It could not start ({err}). Stage keeps its own tempo. Switch it off and on to try again." if err else "Starting.")
        n = int(r.peers)
        out.update(state="together" if n else "alone", peers=n, tempo=round(r.bpm, 2))
        if src == "midi":
            out["text"] = ("MIDI clock leads: Stage follows it now, and nothing here changes the Link tempo. Link stays connected ("
                           + (others(n) if n else "nobody else yet") + ") and leads when the MIDI clock stops.")
        elif not n:
            out.update(leads="stage", text="On, looking for others. Until then Stage keeps its own tempo.")
        else:
            ms = round(info["nudged"] * 60000.0 / r.bpm)
            out.update(in_time=info["in_time"], nudge_ms=ms)
            how = "Paused here, the others play on" if self.clock.paused else "In time" if info["in_time"] else "Sliding into time"
            out["text"] = f"{how}: {others(n)}, {r.bpm:.1f} BPM" + (f", nudged {abs(ms)} ms {'behind' if ms < 0 else 'ahead'}." if abs(ms) >= 2 else ".")
        return out

    def close(self):
        b, self.bridge = self.bridge, None
        self.started = False
        if b is not None:
            self.clock.attach_link(None)
            b.close()
