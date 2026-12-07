"""OSC in and out for Stage: lighting desks, TouchOSC and other visual programs can drive Stage and follow it.

Standard library only (UDP sockets, struct, threads). The small part of OSC 1.0 that is needed is written here:

    encode_message(address, args) -> bytes       int -> i, float -> f (float32; wrap in Float to say so), str -> s,
                                                 bytes -> b, True / False -> T / F, None -> N
    encode_bundle(elements, timetag=1) -> bytes  elements: encoded messages or bundles (1 = "immediately")
    decode_packet(data) -> [(address, args)]     a message, or a bundle flattened in order (timetags are ignored:
                                                 everything is applied as it arrives). Raises OscError for anything
                                                 malformed (one error type, so a receiver can count and drop it).
    to_commands(address, args, deck_info) -> [engine command dicts]   OscError for an unknown or malformed address

OSC IN (off by default; `--osc-in PORT` for one run, or the `osc` setting). `OscIn` owns a UDP socket and a thread.
Packets are decoded and mapped on that thread; the commands go through `engine.submit`, the engine's own queue, so
every engine rule applies and nothing here ever runs on the render thread. Malformed packets and unknown addresses are
counted (`dropped`) and dropped. Two limits keep a runaway controller from flooding the queue: `/stage/set/...` values
are coalesced per control path (the latest value wins, flushed at most 60 times a second), and every command passes a
token bucket (MAX_RATE a second, BURST at once; what does not fit is counted in `limited`). The socket binds 127.0.0.1
unless the setting `in_host` names another address (0.0.0.0 = every interface: anyone on the network can then drive
the show, so the program prints a warning).

OSC OUT (off by default; host, port and rate in the setting). `OscOut` has its own thread that reads the engine's live
packet (safe from any thread) at most `out_rate` times a second (1..60, default 30) and sends one bundle to the
target, so lighting software or another visual program can follow Stage.

Addresses (also in DESIGN.md, "OSC"): ADDRESSES_IN and ADDRESSES_OUT below. Indexes (deck, layer, column) count from 0,
as everywhere in the engine. A "trigger" address fires on a message with no argument or a non-zero first argument; a 0
is a button release (TouchOSC and most surfaces send 1 on press and 0 on release) and is ignored.
"""
import ipaddress
import math
import re
import socket
import struct
import threading
import time

MAX_PACKET = 65507                # the largest UDP payload
MAX_DEPTH = 4                     # bundles inside bundles
MAX_ARGS = 64
MAX_PATH = 120
MAX_RATE, BURST = 500.0, 200.0    # commands a second through the token bucket, and at once
FLUSH_S = 1.0 / 60.0              # coalesced set values go out at most this often
try:                                # one list of launch units for the whole program (stage.clock)
    from .clock import LAUNCH_UNITS as UNITS
except Exception:  # pragma: no cover
    UNITS = ("now", "beat", "bar", "4bars", "phrase")
MAX_PENDING_SETS = 256            # distinct control paths waiting in the coalescing table (more are counted in `limited`)
_PATH_RE = re.compile(r"[A-Za-z0-9_]+(/[A-Za-z0-9_]+)*\Z")
_HOST_RE = re.compile(r"(?=.{1,253}\Z)[A-Za-z0-9]([A-Za-z0-9-]{0,62})(\.[A-Za-z0-9]([A-Za-z0-9-]{0,62}))*\Z")

ADDRESSES_IN = (
    ("/stage/set/<control path> <number|T|F>", "set a control's base value, e.g. /stage/set/layer/2/opacity 0.5"),
    ("/stage/go [unit]", "GO (trigger); unit now | beat | bar | 4bars | phrase, default the launch unit setting"),
    ("/stage/cancel", "CANCEL (trigger)"),
    ("/stage/cue/column <n> [deck]", "cue column n of the current deck (or of `deck`)"),
    ("/stage/cue/column/<n>", "the same as a trigger, for buttons"),
    ("/stage/launch/<deck>/<layer>/<column> [unit]", "launch one cell (trigger)"),
    ("/stage/tap", "tap tempo (trigger)"),
    ("/stage/resync", "beat 1 now (trigger)"),
    ("/stage/blackout [0|1]", "blackout on (1) or off (0); no argument toggles"),
    ("/stage/freeze [0|1]", "freeze on (1) or off (0); no argument toggles"),
    ("/stage/bpm <f>", "set the tempo"),
)
ADDRESSES_OUT = (
    ("/stage/beat <i>", "sent once per new beat: the beat number (counting from 0)"),
    ("/stage/bar <i>", "sent once per new bar: the bar number (counting from 0)"),
    ("/stage/clock/beat <f>", "beat position, every bundle"),
    ("/stage/clock/beat_phase <f>", "0..1 inside the beat"),
    ("/stage/clock/bar_phase <f>", "0..1 inside the bar"),
    ("/stage/clock/bpm <f>", "tempo"),
    ("/stage/audio/level <f>", "sound level 0..1 (also low, mid, high, kick, snare, hat)"),
    ("/stage/audio/bands <f x 8>", "eight band energies, 40 Hz to 16 kHz"),
    ("/stage/layer/<i>/opacity <f>", "every layer's opacity fader (base value)"),
    ("/stage/master <f>", "the master fader"),
)


class OscError(ValueError):
    """Anything malformed: a packet, an address, an argument."""


class Float(float):
    """A float to send as OSC float32 (plain Python floats are sent the same way; this only says so)."""


# ---------------------------------------------------------------------------------------------- encoding

def pad_string(s):
    b = s.encode("utf-8") if isinstance(s, str) else bytes(s)
    return b + b"\x00" * (4 - len(b) % 4)


def _pad_blob(b):
    return struct.pack(">i", len(b)) + b + b"\x00" * ((4 - len(b) % 4) % 4)


def encode_message(address, args=()):
    if not isinstance(address, str) or not address.startswith("/"):
        raise OscError("an OSC address starts with /")
    tags, data = [","], []
    for a in args:
        if a is True:
            tags.append("T")
        elif a is False:
            tags.append("F")
        elif a is None:
            tags.append("N")
        elif isinstance(a, int):
            tags.append("i")
            data.append(struct.pack(">i", a))
        elif isinstance(a, float):
            tags.append("f")
            data.append(struct.pack(">f", a))
        elif isinstance(a, str):
            tags.append("s")
            data.append(pad_string(a))
        elif isinstance(a, (bytes, bytearray)):
            tags.append("b")
            data.append(_pad_blob(bytes(a)))
        else:
            raise OscError(f"cannot send a {type(a).__name__}")
    return pad_string(address) + pad_string("".join(tags)) + b"".join(data)


def encode_bundle(elements, timetag=1):
    out = [b"#bundle\x00", struct.pack(">Q", int(timetag))]
    for e in elements:
        e = bytes(e)
        out.append(struct.pack(">i", len(e)))
        out.append(e)
    return b"".join(out)


# ---------------------------------------------------------------------------------------------- decoding

def _read_string(data, i):
    end = data.find(b"\x00", i)
    if end < 0:
        raise OscError("unterminated string")
    try:
        s = data[i:end].decode("utf-8")
    except UnicodeDecodeError:
        raise OscError("a string is not UTF-8") from None
    nxt = end + 1 + ((4 - (end + 1 - i) % 4) % 4)
    if nxt > len(data):
        raise OscError("string padding runs past the end")
    return s, nxt


def _take(data, i, n):
    if n < 0 or i + n > len(data):
        raise OscError("argument runs past the end")
    return data[i:i + n], i + n


def _finite(x):
    if not math.isfinite(x):
        raise OscError("a number is not finite")
    return x


def _message(data):
    addr, i = _read_string(data, 0)
    if not addr.startswith("/"):
        raise OscError("an address starts with /")
    if i >= len(data):
        return addr, []                                     # an old-style message with no type tags
    tags, i = _read_string(data, i)
    if not tags.startswith(","):
        raise OscError("type tags start with ,")
    tags = tags[1:]
    if len(tags) > MAX_ARGS:
        raise OscError("too many arguments")
    args = []
    for t in tags:
        if t == "i":
            b, i = _take(data, i, 4)
            args.append(struct.unpack(">i", b)[0])
        elif t == "f":
            b, i = _take(data, i, 4)
            args.append(_finite(struct.unpack(">f", b)[0]))
        elif t == "d":
            b, i = _take(data, i, 8)
            args.append(_finite(struct.unpack(">d", b)[0]))
        elif t == "h":
            b, i = _take(data, i, 8)
            args.append(struct.unpack(">q", b)[0])
        elif t == "s" or t == "S":
            s, i = _read_string(data, i)
            args.append(s)
        elif t == "b":
            b, i = _take(data, i, 4)
            n = struct.unpack(">i", b)[0]
            blob, i = _take(data, i, n)
            _, i = _take(data, i, (4 - n % 4) % 4)
            args.append(blob)
        elif t == "T":
            args.append(True)
        elif t == "F":
            args.append(False)
        elif t in ("N", "I"):
            args.append(None)
        else:
            raise OscError(f"unknown type tag {t!r}")
    return addr, args


def decode_packet(data, depth=0):
    """[(address, args)] of one packet (a bundle flattened in order). OscError for anything malformed."""
    data = bytes(data)
    if not data or len(data) > MAX_PACKET or len(data) % 4:
        raise OscError("an OSC packet is a non-empty multiple of 4 bytes")
    if data.startswith(b"#bundle\x00"):
        if depth >= MAX_DEPTH:
            raise OscError("bundles nested too deep")
        if len(data) < 16:
            raise OscError("a bundle needs a time tag")
        out, i = [], 16
        while i < len(data):
            b, i = _take(data, i, 4)
            n = struct.unpack(">i", b)[0]
            if n <= 0 or n % 4:
                raise OscError("bad bundle element size")
            part, i = _take(data, i, n)
            out.extend(decode_packet(part, depth + 1))
        return out
    return [_message(data)]


# ---------------------------------------------------------------------------------------------- addresses -> commands

def _number(a, what):
    if isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(a):
        raise OscError(f"{what} must be a number")
    return float(a)


def _index(a, what):
    if isinstance(a, bool):
        raise OscError(f"{what} must be a whole number")
    if isinstance(a, float):
        if not a.is_integer():
            raise OscError(f"{what} must be a whole number")
        a = int(a)
    if not isinstance(a, int) or not 0 <= a < 10000:
        raise OscError(f"{what} must be a whole number from 0")
    return a


def _seg_index(s, what):
    if not (s.isascii() and s.isdigit()) or len(s) > 4:          # isdigit alone takes superscripts and other scripts
        raise OscError(f"{what} must be a whole number from 0")
    return int(s)


def _trigger(args, words=False):
    """True when a trigger should fire: no argument, a non-zero number, a T, or (where `words`) a unit word checked by
    the caller. Any other word is an error, never a press."""
    if not args:
        return True
    a = args[0]
    if isinstance(a, str):
        if not words:
            raise OscError("a trigger takes no word")
        return True
    if a is None:
        return True
    return bool(_number(a, "the argument")) if not isinstance(a, bool) else a


def _unit(args):
    if args and isinstance(args[0], str):
        if args[0] not in UNITS:
            raise OscError("unit must be one of " + ", ".join(UNITS))
        return args[0]
    return None


def _onoff(args):
    if not args:
        return "toggle"
    a = args[0]
    if isinstance(a, bool):
        return "on" if a else "off"
    v = _number(a, "the argument")
    if v not in (0.0, 1.0):
        raise OscError("0 or 1")
    return "on" if v else "off"


def _deck(deck_info):
    try:
        d = deck_info()[0] if deck_info is not None else 0
        return d if isinstance(d, int) and not isinstance(d, bool) and d >= 0 else 0
    except Exception:
        return 0


def to_commands(address, args, deck_info=None):
    """The engine commands for one OSC message ([] for a button release). OscError when it means nothing."""
    if not isinstance(address, str) or not address.startswith("/stage/"):
        raise OscError("not a /stage/ address")
    rest = address[len("/stage/"):]
    if rest.startswith("set/"):
        path = rest[4:]
        if not path or len(path) > MAX_PATH or not _PATH_RE.match(path):
            raise OscError("bad control path")
        if len(args) != 1:
            raise OscError("set takes one value")
        a = args[0]
        return [dict(cmd="set", path=path, value=a if isinstance(a, bool) else _number(a, "the value"))]
    parts = rest.split("/")
    head = parts[0]
    if head in ("go", "cancel", "tap", "resync") and len(parts) == 1:
        unit = _unit(args) if head == "go" else None
        if not _trigger(args, words=head == "go"):
            return []
        c = dict(cmd=head)
        if unit:
            c["unit"] = unit
        return [c]
    if head in ("blackout", "freeze") and len(parts) == 1:
        return [dict(cmd=head, op=_onoff(args))]
    if head == "bpm" and len(parts) == 1:
        if len(args) != 1:
            raise OscError("bpm takes one number")
        return [dict(cmd="bpm", value=_number(args[0], "bpm"))]
    if head == "cue" and len(parts) >= 2 and parts[1] == "column":
        if len(parts) == 3:
            col = _seg_index(parts[2], "column")
            return [dict(cmd="cue_column", deck=_deck(deck_info), column=col)] if _trigger(args) else []
        if len(parts) == 2:
            if not 1 <= len(args) <= 2:
                raise OscError("cue/column takes the column (and a deck)")
            col = _index(args[0], "column")
            deck = _index(args[1], "deck") if len(args) == 2 else _deck(deck_info)
            return [dict(cmd="cue_column", deck=deck, column=col)]
    if head == "launch" and len(parts) == 4:
        d, l, c = (_seg_index(p, w) for p, w in zip(parts[1:], ("deck", "layer", "column")))
        unit = _unit(args)
        if not _trigger(args, words=True):
            return []
        cmd = dict(cmd="launch_cell", deck=d, layer=l, column=c)
        if unit:
            cmd["unit"] = unit
        return [cmd]
    raise OscError(f"unknown address {address[:60]}")


# ---------------------------------------------------------------------------------------------- settings

DEFAULTS = dict(in_enabled=False, in_host="127.0.0.1", in_port=9000, out_enabled=False, out_host="127.0.0.1",
                out_port=9001, out_rate=30)


def _flag(v):
    if not isinstance(v, bool):
        raise ValueError("must be true or false")
    return v


def _port(v):
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 65535:
        raise ValueError("a port is 1..65535")
    return v


def _in_host(v):
    if not isinstance(v, str):                       # ipaddress takes 0 / False as 0.0.0.0: every interface
        raise ValueError("in_host must be an IPv4 address written as text")
    if v in ("localhost",):
        return "127.0.0.1"
    try:
        return str(ipaddress.IPv4Address(v))
    except (ipaddress.AddressValueError, ValueError, TypeError):
        raise ValueError("in_host must be an IPv4 address (127.0.0.1, 0.0.0.0 or one of this machine's)") from None


def _out_host(v):
    if not isinstance(v, str) or not _HOST_RE.match(v):
        raise ValueError("out_host must be an IPv4 address or a host name")
    return v


def _rate(v):
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 60:
        raise ValueError("out_rate is 1..60 bundles a second")
    return v


_CLEAN = dict(in_enabled=_flag, in_host=_in_host, in_port=_port, out_enabled=_flag, out_host=_out_host, out_port=_port,
              out_rate=_rate)


def clean_settings(v):
    """The `osc` setting from untrusted JSON: every key present, a bad value falls back to its default."""
    out = dict(DEFAULTS)
    if isinstance(v, dict):
        for k, fn in _CLEAN.items():
            if k in v:
                try:
                    out[k] = fn(v[k])
                except ValueError:
                    pass
    return out


def merge_settings(current, c):
    """current + the fields of an `osc_settings` command. ValueError (and nothing changes) for any bad or unknown field."""
    keys = [k for k in c if k not in ("cmd", "g", "target", "adjust")]
    if not keys:
        raise ValueError("osc_settings: nothing to set")
    out = clean_settings(current)
    for k in keys:
        fn = _CLEAN.get(k)
        if fn is None:
            raise ValueError(f"osc_settings: unknown field {str(k)[:32]!r}")
        try:
            out[k] = fn(c[k])
        except ValueError as ex:
            raise ValueError(f"osc_settings: {k}: {ex}") from None
    return out


# ---------------------------------------------------------------------------------------------- OSC in

class OscIn:
    """A UDP socket and a thread: OSC messages in, engine commands out through submit(cmd)."""

    def __init__(self, submit, host="127.0.0.1", port=9000, deck_info=None, max_rate=MAX_RATE, burst=BURST,
                 now=time.monotonic):
        self.submit, self.host, self.port, self.deck_info = submit, host, int(port), deck_info
        self.max_rate, self.burst, self._now = float(max_rate), float(burst), now
        self._tokens, self._t = float(burst), now()
        self._lock = threading.Lock()
        self.received = self.dropped = self.limited = 0
        self.last_address, self.error = None, None
        self._sock, self._thread, self._stop = None, None, threading.Event()
        self._sets, self._flush_at = {}, 0.0

    def start(self):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):                         # Windows: never share the port
                s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
            except OSError:
                pass
            s.bind((self.host, self.port))
            s.settimeout(FLUSH_S)
        except Exception as ex:                       # a busy port, or a port out of range (OverflowError)
            self.error = (f"could not listen on {self.host}:{self.port} "
                          f"({' '.join(str(getattr(ex, 'strerror', None) or ex).split())[:80]})")
            try:
                s.close()
            except Exception:
                pass
            return False
        self._sock, self.error = s, None
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="stage-osc-in", daemon=True)
        self._thread.start()
        return True

    def stop(self, wait=True):
        """wait=False (the render thread): close the socket and let the thread end by itself (it notices within one
        socket timeout, or when a slow submit returns); the port is free at once."""
        self._stop.set()
        s, self._sock = self._sock, None
        if s is not None:
            try:
                s.close()
            except Exception:
                pass
        t, self._thread = self._thread, None
        if wait and t is not None and t is not threading.current_thread():
            t.join(1.0)

    def state(self):
        with self._lock:
            return dict(listening=self._sock is not None and self._thread is not None, host=self.host, port=self.port,
                        received=self.received, dropped=self.dropped, limited=self.limited,
                        last_address=self.last_address, error=self.error)

    # ---- the thread
    def _run(self):
        while not self._stop.is_set():
            s = self._sock
            if s is None:
                break
            try:
                data, _ = s.recvfrom(MAX_PACKET + 1)
            except socket.timeout:
                data = None
            except OSError:
                if self._stop.is_set():
                    break
                data = None                       # Windows reports an ICMP "port unreachable" here: not ours to mind
            if data is not None:
                self.handle(data)
            now = self._now()
            if self._sets and now >= self._flush_at:
                self._flush(now)

    def handle(self, data):
        """One packet (the thread calls it; tests may too). Never raises."""
        try:
            msgs = decode_packet(data)
        except OscError:
            with self._lock:
                self.received += 1
                self.dropped += 1
            return
        except Exception:
            with self._lock:
                self.received += 1
                self.dropped += 1
            return
        for addr, args in msgs:
            with self._lock:
                self.received += 1
            try:
                out = to_commands(addr, args, self.deck_info)
            except OscError:
                with self._lock:
                    self.dropped += 1
                continue
            except Exception:
                with self._lock:
                    self.dropped += 1
                continue
            with self._lock:
                self.last_address = addr[:120]
            for c in out:
                if c["cmd"] == "set":
                    if c["path"] not in self._sets and len(self._sets) >= MAX_PENDING_SETS:
                        with self._lock:
                            self.limited += 1                       # a flood of distinct paths: the table stays small
                        continue
                    self._sets[c["path"]] = c                      # coalesced: the latest value per path wins
                else:
                    self._send(c)

    def _flush(self, now):
        sets, self._sets = self._sets, {}
        self._flush_at = now + FLUSH_S
        for c in sets.values():
            self._send(c)

    def _send(self, c):
        now = self._now()
        self._tokens = min(self.burst, self._tokens + (now - self._t) * self.max_rate)
        self._t = now
        if self._tokens < 1.0:
            with self._lock:
                self.limited += 1
            return
        self._tokens -= 1.0
        try:
            self.submit(c)
        except Exception:
            with self._lock:
                self.dropped += 1


# ---------------------------------------------------------------------------------------------- OSC out

def live_bundle(live, last):
    """(bundle bytes or None, new last) for one live packet. `last` = (beat number, bar number) sent before."""
    clock = live.get("clock") if isinstance(live, dict) else None
    audio = live.get("audio") if isinstance(live, dict) else None
    values = live.get("values") if isinstance(live, dict) else None
    msgs = []

    def f(x):
        return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else 0.0
    beat_n, bar_n = last
    if isinstance(clock, dict):
        beat = f(clock.get("beat"))
        bn, brn = int(math.floor(beat)) % 2 ** 31, int(math.floor(beat / 4.0)) % 2 ** 31   # an OSC int is 32 bits
        if bn != beat_n:
            msgs.append(encode_message("/stage/beat", [bn]))
        if brn != bar_n:
            msgs.append(encode_message("/stage/bar", [brn]))
        beat_n, bar_n = bn, brn
        msgs.append(encode_message("/stage/clock/beat", [beat]))
        for k in ("beat_phase", "bar_phase", "bpm"):
            msgs.append(encode_message(f"/stage/clock/{k}", [f(clock.get(k))]))
    if isinstance(audio, dict):
        for k in ("level", "low", "mid", "high", "kick", "snare", "hat"):
            if k in audio:
                msgs.append(encode_message(f"/stage/audio/{k}", [f(audio.get(k))]))
        bands = audio.get("bands")
        if isinstance(bands, list) and bands:
            msgs.append(encode_message("/stage/audio/bands", [f(b) for b in bands[:8]]))
    if isinstance(values, dict):
        for k, v in values.items():
            if k == "comp/master":
                msgs.append(encode_message("/stage/master", [f(v)]))
            elif isinstance(k, str) and k.startswith("layer/") and k.endswith("/opacity") and k.count("/") == 2:
                msgs.append(encode_message(f"/stage/{k}", [f(v)]))
    if not msgs:
        return None, (beat_n, bar_n)
    return encode_bundle(msgs), (beat_n, bar_n)


class OscOut:
    """A thread that sends the live packet as one OSC bundle, at most `rate` times a second."""

    def __init__(self, live_fn, host="127.0.0.1", port=9001, rate=30):
        self.live_fn, self.host, self.port, self.rate = live_fn, host, int(port), int(rate)
        self.sent = self.errors = 0
        self.error = None
        self._stop, self._thread, self._sock = threading.Event(), None, None
        self._last = (None, None)

    def start(self):
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        except OSError as ex:
            self.error = f"could not open a socket ({ex})"
            return False
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="stage-osc-out", daemon=True)
        self._thread.start()
        return True

    def stop(self, wait=True):
        self._stop.set()
        t, self._thread = self._thread, None
        if wait and t is not None and t is not threading.current_thread():
            t.join(1.0)
        s, self._sock = self._sock, None
        if s is not None:
            try:
                s.close()
            except Exception:
                pass

    def state(self):
        return dict(sending=self._thread is not None, host=self.host, port=self.port, rate=self.rate, sent=self.sent,
                    errors=self.errors, error=self.error)

    def tick(self):
        """One bundle (the thread calls it). Never raises."""
        try:
            data, self._last = live_bundle(self.live_fn(), self._last)
            if data is None or self._sock is None:
                return
            self._sock.sendto(data, (self.host, self.port))
            self.sent += 1
            self.error = None                                 # recovered: no stale error text
        except OSError as ex:
            self.errors += 1
            self.error = " ".join(str(getattr(ex, "strerror", None) or ex).split())[:80]
        except Exception as ex:
            self.errors += 1
            self.error = f"{type(ex).__name__}: {ex}"[:80]

    def _run(self):
        period = 1.0 / max(1, self.rate)
        nxt = time.perf_counter()
        while not self._stop.is_set():
            self.tick()
            nxt += period
            delay = nxt - time.perf_counter()
            if delay < 0:
                nxt, delay = time.perf_counter(), 0.0
            self._stop.wait(delay)


# ---------------------------------------------------------------------------------------------- the bridge

def packet_from_settings(s, in_state=None, out_state=None):
    """The live packet's `osc` key."""
    s = clean_settings(s)
    i = in_state or {}
    o = out_state or {}
    return dict(enabled=bool(s["in_enabled"] or s["out_enabled"]),
                **{"in": dict(enabled=s["in_enabled"], host=i.get("host", s["in_host"]), port=i.get("port", s["in_port"]),
                              listening=bool(i.get("listening", False)), received=i.get("received", 0),
                              dropped=i.get("dropped", 0), limited=i.get("limited", 0),
                              last_address=i.get("last_address"), error=i.get("error")),
                   "out": dict(enabled=s["out_enabled"], host=s["out_host"], port=s["out_port"], rate=s["out_rate"],
                               sending=bool(o.get("sending", False)), sent=o.get("sent", 0), error=o.get("error"))})


class OscBridge:
    """OSC in and out for the engine: starts, stops and restarts them from the `osc` setting and the `osc_settings`
    command (render thread), and reports the live packet's `osc` key.

        b = OscBridge(engine.submit, engine.live, settings=engine.settings, deck_info=fn, in_port_override=None)
        b.command(cmd)     osc_settings: ValueError for a bad field (nothing changes); saved; applied at once
        b.packet()         the live packet's `osc` key
        b.close()
    """

    def __init__(self, submit, live_fn, settings=None, deck_info=None, in_port_override=None, log=None):
        self.submit, self.live_fn, self.settings, self.deck_info = submit, live_fn, settings, deck_info
        self.override = in_port_override
        self.log = log or (lambda m: None)
        self.rx = self.tx = None
        self._applied = None
        self._s = clean_settings(settings.get("osc") if settings is not None else None)
        self.apply()

    def effective(self):
        s = dict(self._s)
        if self.override:
            s["in_enabled"], s["in_port"] = True, int(self.override)
        return s

    def apply(self):
        s = self.effective()
        want_in = (s["in_host"], s["in_port"]) if s["in_enabled"] else None
        want_out = (s["out_host"], s["out_port"], s["out_rate"]) if s["out_enabled"] else None
        have_in = (self.rx.host, self.rx.port) if self.rx is not None else None
        have_out = (self.tx.host, self.tx.port, self.tx.rate) if self.tx is not None else None
        if want_in != have_in or (self.rx is not None and not self.rx.state()["listening"]):
            if self.rx is not None:
                self.rx.stop(wait=False)                       # render thread: never wait for the receiver thread
                self.rx = None
            if want_in is not None:
                self.rx = OscIn(self.submit, host=want_in[0], port=want_in[1], deck_info=self.deck_info)
                if self.rx.start():
                    if want_in[0] != "127.0.0.1":
                        self.log(f"[stage] OSC in listens on {want_in[0]}:{want_in[1]}: anyone on the network can drive the show")
                    self.log(f"[stage] OSC in on {want_in[0]}:{want_in[1]}")
                else:
                    self.log(f"[stage] {self.rx.error}")
        if want_out != have_out:
            if self.tx is not None:
                self.tx.stop(wait=False)
                self.tx = None
            if want_out is not None:
                self.tx = OscOut(self.live_fn, host=want_out[0], port=want_out[1], rate=want_out[2])
                self.tx.start()

    def command(self, c):
        new = merge_settings(self._s, c)
        if self.settings is not None:
            self.settings.update(osc=new)
        self._s = new
        self.apply()

    def packet(self):
        rs = self.rx.state() if self.rx is not None else None
        if rs is None and self.effective()["in_enabled"]:
            rs = dict(listening=False, error="not started")
        p = packet_from_settings(self.effective(), rs, self.tx.state() if self.tx is not None else None)
        return p

    def close(self):
        for part in (self.rx, self.tx):
            if part is not None:
                try:
                    part.stop()
                except Exception:
                    pass
        self.rx = self.tx = None
