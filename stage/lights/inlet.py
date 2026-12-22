"""Art-Net input: a lighting desk's channels move Stage controls. Off by default, on 127.0.0.1 unless a network
interface is chosen.

A channel acts only once it MOVES: a desk that connects with every fader down does not black out the show. Packets that
are not a well-formed ArtDmx, late ones (by their sequence number) and a second sender on the universe are dropped and
counted. A channel may move the faders and dials (_PATH) or do one of ACTIONS (on the way up through half). Everything
goes through engine.submit, so every engine rule applies.
"""
import ipaddress
import re
import socket
import threading
import time

from .protocol import ARTNET_MAX, ARTNET_PORT, DmxError, parse_artdmx

ACTIONS = ("go", "tap", "resync", "blackout", "freeze", "lights_master", "lights_blackout")
_PATH = re.compile(r"(comp/(master|crossfade|macro[0-7])|layer/\d{1,2}/opacity)\Z", re.ASCII)
SOURCE_HOLD = 2.5                      # seconds of silence before another sender may take over
MAX_MAPS = 32
DEFAULTS = dict(enabled=False, host="127.0.0.1", port=0, universe=1, maps=[])


def clean_maps(v):
    if not isinstance(v, list) or len(v) > MAX_MAPS:
        raise ValueError(f"maps is a list of at most {MAX_MAPS} channels")
    out = []
    for m in v:
        ch, to = (m.get("channel"), m.get("to")) if isinstance(m, dict) else (None, None)
        if isinstance(ch, bool) or not isinstance(ch, int) or not 1 <= ch <= 512:
            raise ValueError("a channel is 1 to 512")
        if not isinstance(to, str) or not (to in ACTIONS or _PATH.match(to)):
            raise ValueError("a channel moves comp/master, comp/crossfade, comp/macro0 to 7 or layer/<n>/opacity, or does "
                             + ", ".join(ACTIONS))
        out.append(dict(channel=ch, to=to))
    return out


def merge_input(cur, c):
    out = dict(cur)
    for k, v in c.items():
        if k == "enabled":
            if not isinstance(v, bool):
                raise ValueError("enabled is true or false")
        elif k == "host":
            try:
                v = str(ipaddress.IPv4Address(v if isinstance(v, str) else ""))
            except ValueError:
                raise ValueError("host is one of this computer's addresses") from None
        elif k in ("port", "universe"):
            if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= (65535 if k == "port" else ARTNET_MAX):
                raise ValueError(f"{k} is out of range")
        elif k == "maps":
            v = clean_maps(v)
        else:
            raise ValueError(f"unknown field {str(k)[:32]!r}")
        out[k] = v
    return out


def clean_input(v):
    out = dict(DEFAULTS, maps=[])
    for k in DEFAULTS:
        if isinstance(v, dict) and k in v:
            try:
                out = merge_input(out, {k: v[k]})
            except ValueError:
                pass
    return out


def command_for(to, value, before):
    """The Stage command for one channel's move from `before` to `value` (0..255), or None."""
    if to == "lights_master":
        return dict(cmd="lights", op="set", master=round(value / 255.0, 4))
    if to not in ACTIONS:
        return dict(cmd="set", path=to, value=round(value / 255.0, 5))
    up, was = value >= 128, before >= 128
    if up == was:
        return None
    if to in ("blackout", "freeze"):
        return dict(cmd=to, op="on" if up else "off")
    if to == "lights_blackout":
        return dict(cmd="lights", op="blackout", on=up)
    return dict(cmd=to) if up else None


class ArtNetIn:
    def __init__(self, submit, cfg):
        self.submit, self.cfg = submit, cfg
        self.received = self.dropped = 0
        self.error, self.source = None, None
        self._sock = self._thread = None
        self._stop = threading.Event()
        self._last, self._seq, self._at = None, 0, -1e9

    def start(self):
        s = None
        port = self.cfg["port"] or ARTNET_PORT
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            s.bind((self.cfg["host"], port))
            s.settimeout(0.25)
        except OSError as ex:
            self.error = f"could not listen on {self.cfg['host']}:{port} ({ex.strerror or ex})"[:160]
            if s is not None:
                s.close()
            return False
        self._sock = s
        self._thread = threading.Thread(target=self._run, name="stage-artnet-in", daemon=True)
        self._thread.start()
        return True

    def stop(self):
        """Never waits: the thread ends by itself, the port is free at once."""
        self._stop.set()
        s, self._sock = self._sock, None
        if s is not None:
            s.close()

    def state(self):
        return dict(listening=self._sock is not None, received=self.received, dropped=self.dropped, source=self.source,
                    error=self.error)

    def _run(self):
        while not self._stop.is_set():
            s = self._sock
            if s is None:
                return
            try:
                data, addr = s.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:                                    # closed, or Windows reporting an oversized packet
                if self._stop.wait(0.02):
                    return
                self.dropped += 1
                continue
            try:
                self.handle(data, addr, time.monotonic())
            except Exception:
                self.dropped += 1

    def handle(self, data, addr, now):
        try:
            uni, seq, ch = parse_artdmx(data)
        except DmxError:
            self.dropped += 1
            return
        if uni != self.cfg["universe"]:
            return                                             # another universe: not ours, not an error
        fresh = now - self._at > SOURCE_HOLD
        if not fresh and addr[0] != self.source:
            self.dropped += 1
            return
        if fresh:
            self._last = None
        elif seq and self._seq and (self._seq - seq) % 256 < 20:   # late or repeated
            self.dropped += 1
            return
        self.source, self._at, self._seq = addr[0], now, seq
        self.received += 1
        old, self._last = self._last, ch
        if old is None:
            return
        for m in self.cfg["maps"]:
            i = m["channel"] - 1
            if i < min(len(ch), len(old)) and ch[i] != old[i]:
                c = command_for(m["to"], ch[i], old[i])
                if c is not None:
                    self.submit(c)
