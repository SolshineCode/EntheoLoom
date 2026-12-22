"""Lighting output (stage.lights): packets, the patch, what fixtures follow, safety, the sender and the input.
Every real packet here goes to 127.0.0.1. Broadcast and multicast are only checked against a fake socket."""
import json
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from stage.lights import LightsControl, inlet, patch as P, protocol as X  # noqa: E402
from stage.lights.look import GRID, Look  # noqa: E402
from stage.lights.sender import Sender  # noqa: E402
from stage.render import flashlimit as fl  # noqa: E402

CID = bytes(range(16))


# ---------------------------------------------------------------- packets, against the published layouts
def test_artdmx_bytes_follow_art_net_4():
    d = X.artdmx(0x1234, bytes([1, 2, 3]), seq=7)
    assert d[:8] == b"Art-Net\x00"
    assert d[8:10] == b"\x00\x50"                 # OpCode 0x5000, low byte first
    assert d[10:12] == b"\x00\x0e"                # protocol version 14, high byte first
    assert d[12] == 7 and d[13] == 0              # sequence, physical
    assert d[14] == 0x34 and d[15] == 0x12        # SubUni (low byte), Net (top 7 bits)
    assert d[16:18] == b"\x00\x04"                # length, high byte first, made even
    assert d[18:] == b"\x01\x02\x03\x00"
    assert X.parse_artdmx(d) == (0x1234, 7, b"\x01\x02\x03\x00")


def test_sacn_bytes_follow_e131():
    d = X.sacn(7962, bytes([255]) + bytes(511), seq=9, cid=CID, name="Stage", priority=100)
    assert len(d) == 638
    assert d[0:4] == b"\x00\x10\x00\x00" and d[4:16] == b"ASC-E1.17\x00\x00\x00"
    assert d[16:18] == struct.pack(">H", 0x7000 | 622) and d[18:22] == b"\x00\x00\x00\x04" and d[22:38] == CID
    assert d[38:40] == struct.pack(">H", 0x7000 | 600) and d[40:44] == b"\x00\x00\x00\x02"
    assert d[44:108] == b"Stage".ljust(64, b"\x00") and d[108] == 100 and d[109:111] == b"\x00\x00"
    assert d[111] == 9 and d[112] == 0 and d[113:115] == struct.pack(">H", 7962)
    assert d[115:117] == struct.pack(">H", 0x7000 | 523) and d[117:119] == b"\x02\xa1"
    assert d[119:125] == b"\x00\x00\x00\x01\x02\x01" and d[125] == 0 and d[126] == 255
    assert X.parse_sacn(d)["universe"] == 7962 and X.parse_sacn(d)["terminated"] is False
    assert X.parse_sacn(X.sacn(1, bytes(512), 0, CID, terminated=True))["terminated"] is True
    assert X.multicast_address(7962) == "239.255.31.26"


@pytest.mark.parametrize("bad", [b"", b"Art-Net\x00", b"x" * 530, X.artdmx(1, bytes(4))[:-1],
                                 X.artdmx(1, bytes(4)) + b"\x00", b"Art-Net\x00\x00\x20\x00\x0e" + bytes(10)])
def test_malformed_artdmx_is_refused(bad):
    with pytest.raises(X.DmxError):
        X.parse_artdmx(bad)


def test_malformed_sacn_is_refused():
    good = X.sacn(1, bytes(512), 1, CID)
    for i, v in ((0, 9), (4, 0), (18, 1), (40, 1), (117, 3), (118, 0), (125, 0xDD), (108, 201)):
        b = bytearray(good)
        b[i] = v
        with pytest.raises(X.DmxError):
            X.parse_sacn(bytes(b))
    with pytest.raises(X.DmxError):
        X.parse_sacn(good[:-1])


# ---------------------------------------------------------------- the patch
def fx(**k):
    return P.clean_fixture(dict(dict(id=1, type="rgb", universe=1, address=1), **k))


def test_builtin_types_and_footprints():
    assert P.spans(fx(type="dimmer")) == [(1, 1, 1)]
    assert P.spans(fx(type="rgbw", address=10)) == [(1, 10, 4)]
    assert P.spans(fx(type="custom", channels=["dimmer16", "red", "strobe", "fixed:200"])) == [(1, 1, 5)]


def test_a_strip_runs_on_into_the_next_universe_without_splitting_a_pixel():
    assert P.spans(fx(type="strip", pixels=171)) == [(1, 1, 510), (2, 1, 3)]
    assert P.spans(fx(type="strip", pixels=2, address=508)) == [(1, 508, 3), (2, 1, 3)]


def test_overlap_and_range_are_refused_with_a_reason():
    a = fx(name="Left")
    with pytest.raises(ValueError, match="Left"):
        P.check([a, fx(id=2, address=3)], "artnet")
    P.check([a, fx(id=2, address=4)], "artnet")
    with pytest.raises(ValueError, match="512"):
        P.check([fx(address=511)], "artnet")
    with pytest.raises(ValueError, match="universe"):
        P.check([fx(universe=0)], "sacn")
    with pytest.raises(ValueError, match="universe"):
        P.check([fx(universe=32768)], "artnet")
    assert P.next_free([a], 3, 1) == (1, 4)


@pytest.mark.parametrize("bad", [dict(type="laser"), dict(address=0), dict(address=True), dict(area=[0, 0, 1]),
                                 dict(colour="red"), dict(type="custom", channels=[]), dict(type="strip", pixels=100000),
                                 dict(type="custom", channels=["fixed:300"]), dict(level=float("nan")),
                                 dict(by=dict(kind="clip", points=[[0, 0], [1, 1]]))])
def test_bad_fixtures_are_refused(bad):
    with pytest.raises(ValueError):
        fx(**bad)


# ---------------------------------------------------------------- what the lights do
def grid(rgb=(1.0, 1.0, 1.0)):
    g = np.zeros((GRID[1], GRID[0], 3), np.float32)
    g[:] = rgb
    return g


BASE = dict(grid=None, signals={}, master=1.0, dark=False, frozen=False, limit=False, lights_master=1.0, response="linear")


def run(look, seconds=3.0, hz=40, **k):
    out = None
    for _ in range(max(1, round(seconds * hz))):
        out = look.step(1.0 / hz, **dict(BASE, **k))
    return out


def test_a_par_follows_the_colour_of_its_own_area():
    g = grid((0, 0, 1))
    g[:, :GRID[0] // 2] = (1, 0, 0)
    out = run(Look([fx(area=[0, 0, 0.5, 1]), fx(id=2, address=4, area=[0.5, 0, 1, 1])]), grid=g)
    assert list(out[1][:6]) == [255, 0, 0, 0, 0, 255]


def test_dominant_picks_the_strongest_colour_not_the_muddy_mean():
    g = grid((0, 0.5, 0))
    g[:, :GRID[0] // 4] = (0.5, 0, 0)
    mean = run(Look([fx(vivid=0.0)]), grid=g)[1][:3]
    dom = run(Look([fx(pick="dominant", vivid=0.0)]), grid=g)[1][:3]
    assert mean[0] > 20 and dom[0] == 0 and dom[1] > 120


def test_vivid_makes_a_muted_colour_stronger_and_leaves_grey_and_brightness_alone():
    muted = (0.3, 0.2, 0.2)
    plain, vivid = (run(Look([fx(vivid=v)]), 6.0, grid=grid(muted))[1][:3] for v in (0.0, 1.0))
    assert vivid[0] > plain[0] and vivid[1] < plain[1] and vivid[1] == vivid[2]
    lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]            # noqa: E731
    assert abs(lum(plain) - lum(vivid)) <= 2
    assert list(run(Look([fx(vivid=1.0)]), 6.0, grid=grid((0.5, 0.5, 0.5)))[1][:3]) in ([127] * 3, [128] * 3)
    assert fx()["vivid"] > 0 and fx(type="strip")["vivid"] == 0              # lamps by default, pixels show the picture as it is


def test_smoothing_is_on_by_default_and_never_jumps():
    look = Look([fx()])
    run(look, 1.0, grid=grid((0, 0, 0)))
    assert 0 < run(look, 1 / 40, grid=grid())[1][0] < 60
    assert run(look, 2.0, grid=grid())[1][0] == 255


def test_pixels_are_taken_along_the_line():
    g = grid((0, 0, 0))
    g[:, :, 0] = np.linspace(0, 1, GRID[0])[None]
    out = run(Look([fx(type="strip", pixels=10, area=[0, 0.5, 1, 0.5])]), grid=g)[1][:30:3]
    assert out[0] < 20 and out[9] > 235 and all(b > a for a, b in zip(out, out[1:]))
    back = run(Look([fx(type="strip", pixels=10, area=[1, 0.5, 0, 0.5], order="grb")]), grid=g)[1]
    assert back[1] > 235 and back[28] < 20                       # reversed line, green first


def test_a_strip_over_two_universes_fills_both():
    out = run(Look([fx(type="strip", pixels=171)]), grid=grid())
    assert out[1] == b"\xff" * 510 + b"\x00\x00" and out[2][:4] == b"\xff\xff\xff\x00"


def test_matrix_serpentine_reverses_every_second_row():
    g = grid((0, 0, 0))
    g[:, :, 0] = np.linspace(0, 1, GRID[0])[None]
    f = dict(type="matrix", width=4, height=2)
    a = run(Look([fx(**f)]), grid=g)[1][:24:3]
    b = run(Look([fx(serpentine=True, **f)]), grid=g)[1][:24:3]
    assert list(a[4:]) == list(a[:4]) and list(b[4:]) == list(b[:4])[::-1]


def test_dimmer_and_colour_channels_multiply_back_to_the_light():
    f = fx(type="custom", channels=["dimmer", "red", "green", "blue", "white", "strobe", "fixed:77"], vivid=0.0)
    out = run(Look([f]), 6.0, grid=grid((0.5, 0.25, 0.25)))[1]
    assert abs(out[0] - 128) <= 1 and abs(out[4] - 128) <= 1      # peak on the dimmer, the grey part on white
    assert abs(out[1] - 128) <= 1 and out[2] == out[3] == 0 and out[5] == 0 and out[6] == 77


def test_16_bit_channels_are_coarse_then_fine():
    out = run(Look([fx(type="custom", channels=["dimmer16"], follow="colour", colour="#ffffff", level=0.5)]), 9.0)[1]
    assert abs((out[0] * 256 + out[1]) / 65535 - 0.5 ** 2.2) < 1e-3


def test_strobe_stays_at_zero_until_it_is_assigned_and_while_the_limiter_is_on():
    ch = ["dimmer", "strobe"]
    assert run(Look([fx(type="custom", channels=ch)]), grid=grid())[1][1] == 0
    assert run(Look([fx(type="custom", channels=ch, strobe=1.0)]), grid=grid())[1][1] == 255
    assert run(Look([fx(type="custom", channels=ch, strobe=1.0)]), grid=grid(), limit=True)[1][1] == 0


def test_a_signal_moves_the_level():
    by = dict(kind="audio", source="low", mode="scale", depth=1.0)
    look = Look([fx(follow="colour", colour="#ffffff", by=by)])
    assert run(look, signals=dict(low=1.0))[1][0] == 255
    assert run(look, signals=dict(low=0.0))[1][0] == 0


def test_blackout_is_immediate_master_dims_and_freeze_holds():
    look = Look([fx(type="custom", channels=["red", "fixed:9", "fixed:8:keep"])])
    assert list(run(look, grid=grid())[1][:3]) == [255, 9, 8]
    one = 1 / 40
    assert list(run(look, one, grid=grid(), dark=True)[1][:3]) == [0, 0, 8]
    assert run(look, one, grid=grid(), master=0.5)[1][0] == round(255 * 0.5 ** 2.2)
    assert run(look, one, grid=grid(), lights_master=0.0)[1][0] == 0
    run(look, one, grid=grid())
    assert run(look, 2.0, grid=grid((0, 0, 0)), frozen=True)[1][0] == 255
    assert run(look, one, grid=grid(), frozen=True, dark=True)[1][0] == 0


def transitions(limit, colour, hz, seconds=6.0):
    """One light while the picture strobes: the most opposing transitions in any one second (general or red)."""
    look, v = Look([fx(smooth_ms=0)]), []
    for i in range(int(seconds * 40)):
        g = grid(colour if int(i / 40.0 * hz * 2) % 2 else (0, 0, 0))
        look.step(1 / 40, **dict(BASE, grid=g, limit=limit))
        v.append(look.light[0].copy())
    v = np.array(v)
    red = np.maximum(v[:, 0] - v[:, 1] - v[:, 2], 0)
    worst = 0
    for series, th, dark in ((v @ [0.2126, 0.7152, 0.0722], fl.DELTA_Y, fl.DARK_MAX), (red, fl.DELTA_RED, np.inf)):
        t = fl.count_transitions(series, th, dark)
        worst = max([worst] + [sum(1 for b in t if a <= b < a + 40) for a in t])
    return worst


@pytest.mark.parametrize("colour", [(1, 1, 1), (1, 0, 0)])
@pytest.mark.parametrize("hz", [4.0, 8.0, 15.0])
def test_the_opt_in_limiter_keeps_a_light_within_three_flashes_a_second(colour, hz):
    assert transitions(False, colour, hz) > 6                     # off (the default): nothing is held back
    assert transitions(True, colour, hz) <= 6


# ---------------------------------------------------------------- the sender
class FakeSock:
    def __init__(self):
        self.sent, self.opts, self.closed = [], [], False

    def sendto(self, d, to):
        self.sent.append((d, to))

    def setsockopt(self, *a):
        self.opts.append(a)

    def bind(self, a):
        self.bound = a

    def close(self):
        self.closed = True


def cfg(**k):
    return P.clean_config(dict(dict(host="127.0.0.1", cid=CID.hex()), **k))


def fake():
    s = FakeSock()
    return s, Sender(make_socket=lambda: s, sleep=lambda x: None)


def test_unchanged_frames_become_a_keep_alive():
    s, tx = fake()
    for i in range(80):                                           # two seconds at 40 a second
        tx.send(cfg(), {1: bytes(512)}, now=i / 40.0)
    assert 4 <= len(s.sent) <= 6
    assert [X.parse_artdmx(d)[1] for d, _ in s.sent] == list(range(1, len(s.sent) + 1))


@pytest.mark.parametrize("proto,after", [("artnet", 1), ("sacn", 0)])
def test_sequence_wraps_as_each_protocol_says(proto, after):
    s, tx = fake()
    for i in range(257):
        tx.send(cfg(protocol=proto), {1: bytes([i % 256]) + bytes(511)}, now=i / 40.0)
    q = [X.parse_artdmx(d)[1] if proto == "artnet" else X.parse_sacn(d)["seq"] for d, _ in s.sent]
    assert q[q.index(255) + 1] == after


def test_closing_sends_blackout_and_ends_the_stream():
    s, tx = fake()
    tx.send(cfg(protocol="sacn"), {1: b"\xff" * 512}, now=0.0)
    tx.close()
    got = [X.parse_sacn(d) for d, _ in s.sent[1:]]
    assert [g["terminated"] for g in got] == [False] * 3 + [True] * 3 and not any(any(g["data"]) for g in got)
    assert s.closed


def test_numbering_carries_on_after_a_stop():
    s, tx = fake()                                                # a node that checks the order must not take the restart for old packets
    tx.send(cfg(), {1: b"\x01" * 512}, now=0.0)
    tx.close()
    tx.send(cfg(), {1: b"\x01" * 512}, now=1.0)
    assert [X.parse_artdmx(d)[1] for d, _ in s.sent] == [1, 2, 3, 4, 5]


def test_a_universe_or_target_that_goes_away_is_blacked_out():
    s, tx = fake()
    tx.send(cfg(), {1: b"\xff" * 512, 2: b"\xff" * 512}, now=0.0)
    n = len(s.sent)
    tx.send(cfg(), {1: b"\xff" * 512}, now=0.02)
    assert [x for x in (X.parse_artdmx(d) for d, _ in s.sent[n:]) if x[0] == 2 and not any(x[2])]
    n = len(s.sent)
    tx.send(cfg(host="127.0.0.2"), {1: b"\xff" * 512}, now=0.04)
    assert any(to[0] == "127.0.0.1" and not any(X.parse_artdmx(d)[2]) for d, to in s.sent[n:])


def test_broadcast_and_multicast_only_when_chosen():
    s, tx = fake()
    tx.send(cfg(), {1: bytes(512)}, now=0.0)
    assert s.sent[0][1] == ("127.0.0.1", 6454) and not s.opts      # no SO_BROADCAST: a broadcast address would be refused
    s, tx = fake()
    tx.send(cfg(mode="broadcast"), {1: bytes(512)}, now=0.0)
    assert s.sent[0][1] == ("255.255.255.255", 6454) and (socket.SOL_SOCKET, socket.SO_BROADCAST, 1) in s.opts
    s, tx = fake()
    tx.send(cfg(protocol="sacn", mode="multicast", bind="127.0.0.1"), {258: bytes(512)}, now=0.0)
    assert s.sent[0][1] == ("239.255.1.2", 5568)
    assert (socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton("127.0.0.1")) in s.opts
    for bad in (dict(host="255.255.255.255"), dict(host="239.255.0.1"), dict(host="lights.example"), dict(mode="multicast"),
                dict(protocol="sacn", mode="broadcast"), dict(rate=60), dict(bind="nope"), dict(host="0.0.0.0")):
        with pytest.raises(ValueError):
            P.merge_config(P.clean_config(None), bad)
    assert P.merge_config(cfg(mode="broadcast"), dict(protocol="sacn"))["mode"] == "unicast"


# ---------------------------------------------------------------- the control: commands, undo, saving, the thread
class Mem:
    def __init__(self, d=None):
        self.d = d or {}

    def get(self, k, default=None):
        return json.loads(json.dumps(self.d.get(k))) if self.d.get(k) is not None else default

    def update(self, **k):
        self.d.update(json.loads(json.dumps(k)))


@pytest.fixture
def ctl():
    c = LightsControl(Mem())
    yield c
    c.close()


def test_off_by_default_and_costs_nothing(ctl):
    assert ctl.packet()["on"] is False and not ctl.active and not ctl.wants_picture()
    ctl.command(dict(op="add", type="rgb"))
    assert not ctl.active and ctl._thread is None


def test_add_picks_free_addresses_and_shares_the_picture_out(ctl):
    ctl.command(dict(op="add", type="rgb", count=4))
    f = ctl.api()["fixtures"]
    assert [x["address"] for x in f] == [1, 4, 7, 10] and [x["area"][0] for x in f] == [0, 0.25, 0.5, 0.75]
    with pytest.raises(ValueError):
        ctl.command(dict(op="edit", id=f[1]["id"], address=1))
    assert ctl.api()["fixtures"][1]["address"] == 4
    ctl.command(dict(op="remove", id=f[0]["id"]))
    assert len(ctl.api()["fixtures"]) == 3
    ctl.command(dict(op="undo"))
    assert len(ctl.api()["fixtures"]) == 4
    ctl.command(dict(op="redo"))
    assert len(ctl.api()["fixtures"]) == 3
    for bad in (dict(op="nope"), dict(op="edit", id=99), dict(op="set"), dict(op="set", foo=1), dict(op="add", type="rgb", foo=1),
                dict(op=None), dict(op="add", type="rgb", count=99), dict(op="blackout", on=1)):
        with pytest.raises(ValueError):
            ctl.command(bad)


def test_saved_and_read_back_and_a_damaged_setting_never_stops_the_start():
    m = Mem()
    c = LightsControl(m)
    c.command(dict(op="add", type="strip", pixels=30))
    c.close()
    c = LightsControl(m)
    assert c.api()["fixtures"][0]["pixels"] == 30
    c.close()
    good = dict(type="rgb", id=1, universe=1, address=1)
    for junk, n in ((5, 0), ([], 0), (dict(fixtures=7), 0), (dict(fixtures=[None, good, dict(good, id=2)], rate="x"), 1)):
        c = LightsControl(Mem(dict(lights=junk)))
        assert len(c.api()["fixtures"]) == n and c.rate == 30
        c.close()


def frame(c, **k):
    c.frame(**dict(dict(signals={}, master=1.0, dark=False, frozen=False, limit=False), **k))


def test_real_packets_on_loopback_then_blackout_on_the_way_out(ctl):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    s.settimeout(3.0)
    ctl.command(dict(op="add", type="rgb", follow="colour", colour="#ffffff"))
    ctl.command(dict(op="set", enabled=True, host="127.0.0.1", port=s.getsockname()[1]))
    frame(ctl)
    d, deadline = b"\x00", time.time() + 4
    while d[0] < 255 and time.time() < deadline:
        u, _, d = X.parse_artdmx(s.recv(2048))
    assert u == 1 and d[0] == 255
    ctl.close()
    last = None
    s.settimeout(0.3)
    try:
        while True:
            last = X.parse_artdmx(s.recv(2048))
    except socket.timeout:
        pass
    s.close()
    assert last is not None and not any(last[2]) and ctl._thread is None


def test_switching_off_sends_blackout_and_ends_the_thread(ctl):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    s.settimeout(0.4)
    ctl.command(dict(op="add", type="dimmer", follow="colour", smooth_ms=0))
    ctl.command(dict(op="set", enabled=True, port=s.getsockname()[1]))
    frame(ctl)
    time.sleep(0.4)
    ctl.command(dict(op="set", enabled=False))
    got = []
    try:
        while True:
            got.append(X.parse_artdmx(s.recv(2048))[2][0])
    except socket.timeout:
        pass
    s.close()
    assert 255 in got and got[-1] == 0 and ctl._thread is None


def test_the_lights_blackout_and_master(ctl):
    ctl.command(dict(op="add", type="dimmer", follow="colour", colour="#ffffff"))
    frame(ctl)

    def level(want):
        end = time.time() + 4
        while time.time() < end:
            ctl.watch()
            p = ctl.preview()["fixtures"]
            if p and p[0]["dmx"][0] == want:
                return True
            time.sleep(0.02)
        return False
    assert level(255)
    ctl.command(dict(op="blackout", on=True))
    assert level(0)
    ctl.command(dict(op="blackout"))
    ctl.command(dict(op="set", master=0.5))
    assert level(round(255 * 0.5 ** 2.2))
    assert ctl.packet()["sent"] == 0                               # the preview alone sends nothing


def test_a_run_override_is_not_saved():
    m = Mem(dict(lights=dict(enabled=True)))
    c = LightsControl(m, override=False)
    c.command(dict(op="set", master=0.4))
    assert c.packet()["on"] is False
    c.close()
    assert m.d["lights"]["enabled"] is True and m.d["lights"]["master"] == 0.4


# ---------------------------------------------------------------- Art-Net input
def desk(maps):
    got = []
    return inlet.ArtNetIn(got.append, dict(host="127.0.0.1", port=0, universe=1, maps=inlet.clean_maps(maps))), got


def test_input_acts_only_when_a_channel_moves():
    i, got = desk([dict(channel=1, to="comp/master"), dict(channel=2, to="go")])
    a = ("127.0.0.1", 50000)
    i.handle(X.artdmx(1, bytes([0, 0]), 1), a, 0.0)
    assert got == []                                               # a desk that connects at zero does not black out the show
    i.handle(X.artdmx(1, bytes([255, 0]), 2), a, 0.1)
    assert got == [dict(cmd="set", path="comp/master", value=1.0)]
    i.handle(X.artdmx(1, bytes([255, 200]), 3), a, 0.2)
    i.handle(X.artdmx(1, bytes([255, 210]), 4), a, 0.3)
    assert got[1:] == [dict(cmd="go")]


def test_input_is_strict_about_packets_order_universe_and_source():
    i, got = desk([dict(channel=1, to="comp/master")])
    a = ("127.0.0.1", 50000)
    i.handle(X.artdmx(1, bytes([0, 0]), 10), a, 0.0)
    i.handle(b"junk", a, 0.0)
    i.handle(X.artdmx(2, bytes([255, 0]), 11), a, 0.0)
    i.handle(X.artdmx(1, bytes([255, 0]), 9), a, 0.0)              # late
    i.handle(X.artdmx(1, bytes([255, 0]), 11), ("127.0.0.9", 1), 0.0)     # a second desk
    assert got == [] and i.state()["dropped"] == 3
    i.handle(X.artdmx(1, bytes([128, 0]), 11), a, 0.1)
    assert abs(got[0]["value"] - 128 / 255) < 1e-4
    for bad in ([dict(channel=0, to="go")], [dict(channel=1, to="show_new")], [dict(channel=1, to="../x")], 5):
        with pytest.raises(ValueError):
            inlet.clean_maps(bad)
