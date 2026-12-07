"""Keys in the output window: the essentials stay under the performer's hand when the browser panel is gone.

`key_commands` turns one glfw key event into the engine commands the panel would send (so every engine rule applies);
it is pure and takes the glfw module (or a fake) so it can be tested without a window. Only a plain key press counts
(not a release, not a key repeat, nothing with Ctrl, Alt or Super held: Ctrl+R is the recording key and is handled
by the window itself). Esc and every other key do nothing.

    B blackout / restore       F freeze / unfreeze the output (B also releases a freeze)
    Space GO (the launch unit)                  Backspace CANCEL              Enter GO now
    1..9, 0   cue column 1..10 of the current deck           [ ]  previous / next deck
    T tap tempo                R resync                      H  show or hide this list in the output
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
