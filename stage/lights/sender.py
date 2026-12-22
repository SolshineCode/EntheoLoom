"""Sends channel frames over UDP (used only by the lights thread, never the render thread).

A changed frame goes out at once; an unchanged one three times and then every 0.9 s, the keep-alive both protocols ask
for. A universe or target that goes away, and closing, get blackout frames first (three, against lost packets; for sACN
then three with the "stream terminated" bit, so receivers let go at once instead of waiting for a time-out).
Sending to everyone happens only in the modes that say so: in unicast mode the socket never gets the broadcast right, so
the system itself refuses a broadcast address.
"""
import socket
import time

from . import protocol as _x

REPEAT, KEEP_ALIVE = 3, 0.9
ZERO = bytes(_x.SLOTS)


def _udp():
    return socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


class Sender:
    def __init__(self, make_socket=_udp, sleep=time.sleep):
        self._make, self._sleep = make_socket, sleep
        self._sock = self._key = self._cfg = None
        self._uni = {}                                 # universe -> [last frame, times sent, when]
        self._seq = {}                                 # universe -> last number used; kept over a stop, so it carries on
        self.sent = self.errors = 0
        self.error = None

    @staticmethod
    def _keyed(c):
        return tuple(c[k] for k in ("protocol", "mode", "host", "broadcast", "port", "bind", "cid", "priority"))

    def _open(self, c):
        s = self._make()
        try:
            if c["bind"]:
                s.bind((c["bind"], 0))
            if c["mode"] == "broadcast":
                s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            elif c["mode"] == "multicast":
                s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
                if c["bind"]:
                    s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(c["bind"]))
        except OSError:
            s.close()
            raise
        self._sock, self._key, self._cfg = s, self._keyed(c), dict(c)

    def _put(self, uni, frame, terminated=False):
        c, seq = self._cfg, self._seq.get(uni, 0)
        if c["protocol"] == "sacn":
            seq = (seq + 1) % 256
            port = _x.SACN_PORT
            data = _x.sacn(uni, frame, seq, bytes.fromhex(c["cid"]), priority=c["priority"], terminated=terminated)
        else:
            seq = seq % 255 + 1                         # 1..255: 0 would mean "no sequence"
            data, port = _x.artdmx(uni, frame, seq), _x.ARTNET_PORT
        self._seq[uni] = seq
        host = dict(unicast=c["host"], broadcast=c["broadcast"]).get(c["mode"]) or _x.multicast_address(uni)
        self._sock.sendto(data, (host, c["port"] or port))
        self.sent += 1

    def send(self, cfg, frames, now):
        """The frames of this tick. Never raises: a problem is in `error` and the next tick tries again."""
        try:
            if self._sock is not None and self._keyed(cfg) != self._key:
                self.close()
            gone = [u for u in self._uni if u not in frames]
            if gone and self._sock is not None:
                self._dark(gone)
            if not frames:
                return
            if self._sock is None:
                self._open(cfg)
            for u, frame in frames.items():
                st = self._uni.setdefault(u, [None, 0, now])
                if frame != st[0]:
                    st[0], st[1] = frame, 0
                if st[1] < REPEAT or now - st[2] >= KEEP_ALIVE:
                    self._put(u, frame)
                    st[1], st[2] = st[1] + 1, now
            self.error = None
        except (OSError, ValueError) as ex:
            self.errors += 1
            self.error = " ".join(str(getattr(ex, "strerror", None) or ex).split())[:120]

    def _dark(self, unis):
        for end in ((False, True) if self._cfg["protocol"] == "sacn" else (False,)):
            for _ in range(REPEAT):
                for u in unis:
                    try:
                        self._put(u, ZERO, terminated=end)
                    except OSError:
                        self.errors += 1
                self._sleep(0.01)
        for u in unis:
            self._uni.pop(u, None)

    def close(self):
        """Blackout, then let the socket go."""
        if self._sock is None:
            return
        self._dark(list(self._uni))
        s, self._sock, self._key = self._sock, None, None
        s.close()
