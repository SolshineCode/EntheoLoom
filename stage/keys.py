"""Keys in the output window: the essentials stay under the performer's hand when the browser panel is gone.

`key_commands` turns one glfw key event into the engine commands the panel would send (so every engine rule applies);
it is pure and takes the glfw module (or a fake) so it can be tested without a window. Only a plain key press counts
(not a release, not a key repeat, nothing with Ctrl, Alt or Super held: Ctrl+R is the recording key and is handled
by the window itself). Esc and every other key do nothing.

    B blackout / restore       F freeze / unfreeze the output (B also releases a freeze)
    Space GO (the launch unit)                  Backspace CANCEL              Enter GO now
    1..9, 0   cue column 1..10 of the current deck           [ ]  previous / next deck
    T tap tempo                R resync                      H  show or hide this list in the output
    V fly by hand on / off (FlyKeys below: while it is on W A S D Q E, the arrows, J L K I, C, Space and R are its own)
"""
import time

HELP_LINES = (
    "STAGE KEYS (H hides this)",
    "B           blackout / restore",
    "F           freeze / unfreeze the picture",
    "Space       GO (launch unit)",
    "Backspace   CANCEL",
    "Enter       GO now",
    "1 - 9, 0    cue column 1 - 10",
    "[  ]        previous / next deck",
    "T           tap tempo",
    "R           resync the beat",
    "Ctrl+R      record",
    "H           this list",
    "V           fly by hand on / off. While it is on:",
    "  W A S D   forward, left, back, right    Q E  down, up",
    "  arrows    look / turn (also J L K I)    C  camera / model",
    "  Shift fast, Ctrl or Z slow, Space stop, R put back",
)

_MODS = ("MOD_CONTROL", "MOD_ALT", "MOD_SUPER")


def _k(g, name):
    return getattr(g, name, None)


def key_commands(key, action, mods, g, deck_info=None):
    """The engine commands for one key event ([] when it means nothing). `deck_info()` returns (current deck index,
    number of decks) for the keys that need it; without it, or when it fails, those keys do nothing."""
    if action != _k(g, "PRESS") or key is None:
        return []
    blocked = 0
    for name in _MODS:
        blocked |= _k(g, name) or 0
    if mods & blocked:
        return []

    def is_(*names):
        return any(key == _k(g, n) for n in names if _k(g, n) is not None)

    if is_("KEY_B"):
        return [dict(cmd="blackout", op="toggle")]
    if is_("KEY_F"):
        return [dict(cmd="freeze", op="toggle")]
    if is_("KEY_SPACE"):
        return [dict(cmd="go")]                       # no unit: the engine's launch unit setting (the panel's selector)
    if is_("KEY_BACKSPACE"):
        return [dict(cmd="cancel")]
    if is_("KEY_ENTER", "KEY_KP_ENTER"):
        return [dict(cmd="go", unit="now")]
    if is_("KEY_T"):
        return [dict(cmd="tap")]
    if is_("KEY_R"):
        return [dict(cmd="resync")]
    col = None
    for n in range(10):
        if is_(f"KEY_{n}", f"KEY_KP_{n}"):
            col = 9 if n == 0 else n - 1
            break
    step = -1 if is_("KEY_LEFT_BRACKET") else 1 if is_("KEY_RIGHT_BRACKET") else 0
    if col is None and not step:
        return []
    try:
        deck, count = deck_info()
    except Exception:
        return []
    if not isinstance(deck, int) or not isinstance(count, int) or count < 1:
        return []
    if col is not None:
        return [dict(cmd="cue_column", deck=deck, column=col)]
    return [dict(cmd="deck_select", deck=(deck + step) % count)]


class HelpState:
    """The help overlay: shown while H is held, or kept up by a quick tap until the next press."""

    def __init__(self, now=time.monotonic, hold_s=0.4):
        self._now, self.hold_s = now, float(hold_s)
        self.visible = False
        self._down = None

    def press(self):
        if self.visible:                           # a press on a visible list hides it
            self.visible, self._down = False, None
            return
        self.visible, self._down = True, self._now()

    def release(self):
        down, self._down = self._down, None
        if down is not None and self._now() - down >= self.hold_s:
            self.visible = False                   # it was held: gone when the key goes up


_FLY_NAMES = {"KEY_SPACE": "space", "KEY_LEFT": "left", "KEY_RIGHT": "right", "KEY_UP": "up", "KEY_DOWN": "down",
              "KEY_LEFT_SHIFT": "shift", "KEY_RIGHT_SHIFT": "shift", "KEY_LEFT_CONTROL": "ctrl", "KEY_RIGHT_CONTROL": "ctrl"}
_FLY_NAMES.update({"KEY_" + c.upper(): c for c in "abcdefghijklmnopqrstuvwxyz"})


class FlyKeys:
    """Hands-on flying from the output window (stage.humanfly): turns key events into `humanfly` commands.

    `event()` returns None for a key that is not this mode's (the window's other keys then work as always) and a list
    of commands (maybe empty) for one it took. While flying is off only V is taken. While it is on, W A S D Q E, the
    arrows and J L K I are held axes, Shift is fast, Ctrl or Z slow, Space stops, R puts back, C switches between the
    camera and the model, V leaves. Alt and Super are never taken. `is_on()` says whether flying is on (the engine's
    word: it may have been switched from the panel)."""
    KEEP_S = 0.5                         # held axes are said again this often (stage.humanfly.HOLD_S lets go without it)

    def __init__(self, is_on):
        from . import humanfly as _hf
        self._hf, self._is_on = _hf, is_on
        self.held, self.fast, self.slow = set(), False, set()
        self._said = None                # when the axes were last sent

    def _name(self, key, g):
        for attr, name in _FLY_NAMES.items():
            if key is not None and key == getattr(g, attr, None):
                return name
        return None

    def _axes(self):
        return dict(cmd="humanfly", axes=self._hf.axes_from(self.held), fast=self.fast, slow=bool(self.slow))

    def _on(self):
        try:
            return bool(self._is_on())
        except Exception:
            return False

    def event(self, key, action, mods, g):
        hf = self._hf
        name = self._name(key, g)
        if name is None or mods & ((getattr(g, "MOD_ALT", 0) or 0) | (getattr(g, "MOD_SUPER", 0) or 0)):
            return None
        press, release = action == getattr(g, "PRESS", None), action == getattr(g, "RELEASE", None)
        ctrl = bool(mods & (getattr(g, "MOD_CONTROL", 0) or 0))
        if not self._on():
            if self.held or self.fast or self.slow:      # switched off elsewhere with a key down: forget it
                self.held, self.fast, self.slow, self._said = set(), False, set(), None
                if name in hf.KEYS and release:
                    return []
            if name == hf.KEY_TOGGLE and not ctrl:
                return [dict(cmd="humanfly", toggle="on")] if press else []
            return None
        if name == hf.KEY_TOGGLE and not ctrl:
            if press:
                self.held, self.fast, self.slow, self._said = set(), False, set(), None
                return [dict(cmd="humanfly", toggle="on")]
            return []
        if name in ("shift", "ctrl", "z"):
            was = (self.fast, bool(self.slow))
            if name == "shift":
                self.fast = press or (self.fast and not release)
            elif press:
                self.slow.add(name)
            elif release:
                self.slow.discard(name)
            return [self._axes()] if (self.fast, bool(self.slow)) != was and self.held else []
        if name in hf.KEYS:
            if press:
                self.held.add(name)
                self.fast = bool(mods & (getattr(g, "MOD_SHIFT", 0) or 0)) or self.fast
            elif release:
                self.held.discard(name)
            else:
                return []
            return [self._axes()]
        if name in (hf.KEY_STOP, hf.KEY_RESET, hf.KEY_MODE) and not ctrl:
            if not press:
                return []
            if name == hf.KEY_STOP:
                self.held = set()
            return [dict(cmd="humanfly", **({"stop": True} if name == hf.KEY_STOP else {"reset": True} if name == hf.KEY_RESET else {"toggle": "mode"}))]
        return None

    def keepalive(self, now):
        """Called every frame: the held axes again, every KEEP_S, so the engine knows the hand is still there."""
        if not self.held:
            return []
        if not self._on():
            self.held, self.fast, self.slow, self._said = set(), False, set(), None
            return []
        if self._said is not None and now - self._said < self.KEEP_S:
            return []
        self._said = now
        return [self._axes()]

    def blur(self):
        """The window lost the focus: no key release will come, so every key is let go."""
        if not (self.held or self.fast or self.slow):
            return []
        self.held, self.fast, self.slow, self._said = set(), False, set(), None
        return [self._axes()]
