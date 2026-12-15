"""How fast the processor is running, as a share of its nominal speed.

A laptop that gets hot, or that saves power, slows its processor down: on 2026-12-14 a GTX 1650 Ti laptop on mains
power dropped Stage from 60 to about 25 frames a second while Windows reported the processor at 35% of its nominal
speed, with nothing else busy. Every step of the frame got three times slower together; no setting in Stage was the
cause. This module only reads the number, so that the health readout can say so (stage.safety.Health).

Windows: the counter "\\Processor Information(_Total)\\% Processor Performance" through pdh.dll (no extra package).
Other systems: unknown (None). Reading never raises and never blocks the frame: one counter read every few seconds.
"""
import ctypes
import math
import sys
import time

MAX_SPEED = 4.0             # turbo can report well above 1; anything above this is a broken reading, capped
SLOW = 0.6                  # below this share of its nominal speed, the processor is being held back
GIVE_UP = 5                 # failed reads in a row before the counter is left alone
COUNTER = "\\Processor Information(_Total)\\% Processor Performance"


def _pdh_reader():
    """(read, close) for the Windows counter, or (None, None) where there is none. read() returns per cent."""
    if sys.platform != "win32":
        return None, None
    try:
        pdh = ctypes.windll.pdh
        query, counter = ctypes.c_void_p(), ctypes.c_void_p()
        if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
            return None, None
        if pdh.PdhAddEnglishCounterW(query, COUNTER, 0, ctypes.byref(counter)) != 0:
            pdh.PdhCloseQuery(query)
            return None, None
        pdh.PdhCollectQueryData(query)

        class Value(ctypes.Structure):
            _fields_ = [("status", ctypes.c_ulong), ("value", ctypes.c_double)]

        def read():
            if pdh.PdhCollectQueryData(query) != 0:
                raise OSError("the counter did not answer")
            v = Value()
            if pdh.PdhGetFormattedCounterValue(counter, 0x00000200, None, ctypes.byref(v)) != 0 or v.status not in (0, 1):
                raise OSError("the counter has no value")                    # 0x200: as a double
            return v.value

        def close():
            pdh.PdhCloseQuery(query)
        return read, close
    except Exception:                                                       # noqa: BLE001 - no counter is not an error
        return None, None


class CpuSpeed:
    """`value()`: the processor's speed as a share of nominal (0.35 = held back to 35%), or None when unknown. It
    asks the counter at most every `every` seconds and gives the last answer in between; `read` (per cent) is for
    tests. A counter that fails GIVE_UP times in a row is not asked again (`dead`)."""

    def __init__(self, read="system", now=time.monotonic, every=3.0):
        self._close = None
        if read == "system":
            read, self._close = _pdh_reader()
        self._read, self._now, self._every = read, now, float(every)
        self._at, self._last, self._fails, self.dead = -math.inf, None, 0, read is None

    def value(self):
        if self.dead:
            return None
        t = self._now()
        if t - self._at < self._every:
            return self._last
        self._at = t
        try:
            v = float(self._read()) / 100.0
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError("not a speed")
            self._last, self._fails = min(v, MAX_SPEED), 0
        except Exception:                                                   # noqa: BLE001 - a show never stops for this
            self._last = None
            self._fails += 1
            if self._fails >= GIVE_UP:
                self.dead = True
        return self._last

    def close(self):
        c, self._close, self.dead = self._close, None, True
        if c is not None:
            try:
                c()
            except Exception:                                               # noqa: BLE001
                pass
