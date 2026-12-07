"""stage.osc: OSC 1.0 encoding against the spec's own byte strings, the address map onto engine commands, the settings,
and real UDP round trips on 127.0.0.1 (OSC in through a fake engine queue, OSC out to a socket opened here)."""
import socket
import struct
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import osc  # noqa: E402

# The two examples of the OSC 1.0 specification (opensoundcontrol.org, "OSC Message Examples").
SPEC_A = bytes.fromhex("2f6f7363696c6c61746f722f342f6672657175656e6379002c66000043dc0000")
SPEC_B = bytes.fromhex("2f666f6f000000002c69697366660000000003e8ffffffff68656c6c6f0000003f9df3b640b5b22d")


# ------------------------------------------------------------------ encoding

def test_encode_matches_the_spec_examples_byte_for_byte():
    assert osc.encode_message("/oscillator/4/frequency", [osc.Float(440.0)]) == SPEC_A
    assert osc.encode_message("/foo", [1000, -1, "hello", osc.Float(1.234), osc.Float(5.678)]) == SPEC_B


def test_python_floats_are_float32_and_bools_are_T_F():
    assert osc.encode_message("/a", [0.5]) == b"/a\x00\x00,f\x00\x00" + struct.pack(">f", 0.5)
    assert osc.encode_message("/a", [True, False]) == b"/a\x00\x00,TF\x00"
    assert osc.encode_message("/a", []) == b"/a\x00\x00,\x00\x00\x00"


def test_strings_are_padded_to_four_bytes_with_at_least_one_null():
    assert osc.pad_string("abc") == b"abc\x00"
    assert osc.pad_string("abcd") == b"abcd\x00\x00\x00\x00"
    assert osc.pad_string("") == b"\x00\x00\x00\x00"


def test_blob_and_bundle_encoding():
    m = osc.encode_message("/b", [b"\x01\x02\x03"])
    assert m == b"/b\x00\x00,b\x00\x00" + struct.pack(">i", 3) + b"\x01\x02\x03\x00"
    b = osc.encode_bundle([SPEC_A], timetag=1)
    assert b == b"#bundle\x00" + struct.pack(">Q", 1) + struct.pack(">i", len(SPEC_A)) + SPEC_A


def test_decode_round_trips_messages_and_nested_bundles():
    assert osc.decode_packet(SPEC_A) == [("/oscillator/4/frequency", [440.0])]
    (addr, args), = osc.decode_packet(SPEC_B)
    assert addr == "/foo" and args[:3] == [1000, -1, "hello"]
    assert args[3] == pytest.approx(1.234, abs=1e-6) and args[4] == pytest.approx(5.678, abs=1e-6)
    inner = osc.encode_bundle([osc.encode_message("/x", [1])])
    outer = osc.encode_bundle([SPEC_A, inner])
    assert osc.decode_packet(outer) == [("/oscillator/4/frequency", [440.0]), ("/x", [1])]
    tags = osc.encode_message("/t", [True, False, None, b"zz"])
    assert osc.decode_packet(tags) == [("/t", [True, False, None, b"zz"])]


def test_decode_reads_doubles_and_64_bit_ints_and_an_old_message_without_type_tags():
    m = b"/d\x00\x00,dh\x00" + struct.pack(">d", 0.25) + struct.pack(">q", -5)
    assert osc.decode_packet(m) == [("/d", [0.25, -5])]
    assert osc.decode_packet(b"/n\x00\x00") == [("/n", [])]


@pytest.mark.parametrize("junk", [
    b"", b"\x00", b"abc", b"/x", b"/x\x00\x00,i\x00\x00", b"/x\x00\x00,i\x00\x00\x00\x00",
    b"/x\x00\x00,q\x00\x00", b"/x\x00\x00,s\x00\x00abcd", b"#bundle\x00" + b"\x00" * 7,
    b"#bundle\x00" + b"\x00" * 8 + struct.pack(">i", 100) + b"/x\x00\x00",
    b"#bundle\x00" + b"\x00" * 8 + struct.pack(">i", -4),
    b"/x\x00\x00,b\x00\x00" + struct.pack(">i", 1 << 30), b"\xff\xfe\x00\x00,\x00\x00\x00",
    b"/x\x00\x00,f\x00\x00" + struct.pack(">f", float("nan")), b"/x\x00\x00,i" + b"i" * 200 + b"\x00\x00",
])
def test_malformed_packets_raise_one_error_type(junk):
    with pytest.raises(osc.OscError):
        osc.decode_packet(junk)


def test_deeply_nested_bundles_are_refused():
    p = osc.encode_message("/x", [])
    for _ in range(10):
        p = osc.encode_bundle([p])
    with pytest.raises(osc.OscError):
        osc.decode_packet(p)


# ------------------------------------------------------------------ addresses -> engine commands

def cmds(addr, *args, deck=(2, 4)):
    return osc.to_commands(addr, list(args), deck_info=lambda: deck)


def test_set_maps_a_control_path_and_a_number():
    assert cmds("/stage/set/layer/2/opacity", 0.5) == [dict(cmd="set", path="layer/2/opacity", value=0.5)]
    assert cmds("/stage/set/comp/macro3", 1) == [dict(cmd="set", path="comp/macro3", value=1.0)]
    assert cmds("/stage/set/layer/0/bypass", True) == [dict(cmd="set", path="layer/0/bypass", value=True)]


def test_transport_and_clock_addresses():
    assert cmds("/stage/go") == [dict(cmd="go")]
    assert cmds("/stage/go", "bar") == [dict(cmd="go", unit="bar")]
    assert cmds("/stage/go", 1.0) == [dict(cmd="go")]
    assert cmds("/stage/go", 0.0) == [], "a button release (0) is ignored"
    assert cmds("/stage/cancel") == [dict(cmd="cancel")]
    assert cmds("/stage/tap") == [dict(cmd="tap")]
    assert cmds("/stage/resync") == [dict(cmd="resync")]
    assert cmds("/stage/bpm", 128.0) == [dict(cmd="bpm", value=128.0)]
    assert cmds("/stage/cue/column", 3) == [dict(cmd="cue_column", deck=2, column=3)]
    assert cmds("/stage/cue/column", 3, 1) == [dict(cmd="cue_column", deck=1, column=3)]
    assert cmds("/stage/cue/column/5", 1.0) == [dict(cmd="cue_column", deck=2, column=5)]
    assert cmds("/stage/cue/column/5", 0.0) == []
    assert cmds("/stage/launch/0/1/2") == [dict(cmd="launch_cell", deck=0, layer=1, column=2)]
    assert cmds("/stage/launch/0/1/2", "now") == [dict(cmd="launch_cell", deck=0, layer=1, column=2, unit="now")]


def test_blackout_and_freeze_take_0_or_1_and_toggle_without_an_argument():
    assert cmds("/stage/blackout", 1) == [dict(cmd="blackout", op="on")]
    assert cmds("/stage/blackout", 0.0) == [dict(cmd="blackout", op="off")]
    assert cmds("/stage/blackout") == [dict(cmd="blackout", op="toggle")]
    assert cmds("/stage/freeze", True) == [dict(cmd="freeze", op="on")]
    assert cmds("/stage/freeze", 0) == [dict(cmd="freeze", op="off")]


@pytest.mark.parametrize("addr,args", [
    ("/stage/set/layer/2/opacity", []), ("/stage/set/layer/2/opacity", ["x"]), ("/stage/set/", [1.0]),
    ("/stage/set/layer/../x", [1.0]), ("/stage/set/" + "a" * 200, [1.0]), ("/stage/set/layer/2/opacity", [float("inf")]),
    ("/stage/bpm", []), ("/stage/bpm", ["fast"]), ("/stage/cue/column", []), ("/stage/cue/column", [-1]),
    ("/stage/cue/column", [2.5]), ("/stage/launch/0/1", []), ("/stage/launch/a/b/c", []), ("/stage/launch/0/1/2/3", []),
    ("/stage/blackout", [2]), ("/stage/blackout", ["on"]), ("/stage/nope", []), ("/other/go", []), ("/stage/go", ["sometime"]),
])
def test_unknown_or_malformed_addresses_raise(addr, args):
    with pytest.raises(osc.OscError):
        cmds(addr, *args)


def test_cue_column_without_a_deck_lookup_uses_deck_0():
    assert osc.to_commands("/stage/cue/column", [1]) == [dict(cmd="cue_column", deck=0, column=1)]
    assert osc.to_commands("/stage/cue/column", [1], deck_info=lambda: 1 / 0) == [dict(cmd="cue_column", deck=0, column=1)]


def test_the_address_list_documents_every_address():
    text = " ".join(a for a, _ in osc.ADDRESSES_IN)
    for a in ("/stage/set/", "/stage/go", "/stage/cancel", "/stage/cue/column", "/stage/launch/", "/stage/tap", "/stage/blackout",
              "/stage/freeze", "/stage/bpm"):
        assert a in text


# ------------------------------------------------------------------ settings

def test_settings_defaults_are_off_and_on_loopback():
    s = osc.clean_settings(None)
    assert s == dict(in_enabled=False, in_host="127.0.0.1", in_port=9000, out_enabled=False, out_host="127.0.0.1",
                     out_port=9001, out_rate=30)


def test_settings_validation_and_merge():
    s = osc.merge_settings(osc.clean_settings(None), dict(cmd="osc_settings", in_enabled=True, in_port=8000, out_rate=60))
    assert s["in_enabled"] is True and s["in_port"] == 8000 and s["out_rate"] == 60
    for bad in (dict(in_port=0), dict(in_port=70000), dict(in_port="9000"), dict(in_enabled=1), dict(out_rate=0),
                dict(out_rate=61), dict(out_host="not a host!"), dict(in_host="example.com"), dict(nope=1), dict()):
        with pytest.raises(ValueError):
            osc.merge_settings(s, dict(bad, cmd="osc_settings"))
    assert osc.merge_settings(s, dict(cmd="osc_settings", in_host="0.0.0.0"))["in_host"] == "0.0.0.0"
    assert osc.merge_settings(s, dict(cmd="osc_settings", out_host="lights.local"))["out_host"] == "lights.local"
    assert osc.clean_settings(dict(in_port="x", out_rate=12, junk=1))["in_port"] == 9000, "a bad value drops only itself"


# ------------------------------------------------------------------ real sockets on 127.0.0.1

class Sink:
    def __init__(self):
        self.cmds = []

    def submit(self, c, source=None):
        self.cmds.append(c)
        return len(self.cmds)


def free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def wait(pred, timeout=3.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_osc_in_receives_counts_and_drops_without_raising():
    sink, port = Sink(), free_port()
    rx = osc.OscIn(sink.submit, host="127.0.0.1", port=port, deck_info=lambda: (0, 1))
    rx.start()
    try:
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        tx.sendto(osc.encode_message("/stage/go", []), ("127.0.0.1", port))
        tx.sendto(b"garbage", ("127.0.0.1", port))
        tx.sendto(osc.encode_message("/stage/nope", []), ("127.0.0.1", port))
        tx.sendto(osc.encode_bundle([osc.encode_message("/stage/tap", []), osc.encode_message("/stage/bpm", [124.0])]),
                  ("127.0.0.1", port))
        assert wait(lambda: len(sink.cmds) >= 3)
        assert sink.cmds[:3] == [dict(cmd="go"), dict(cmd="tap"), dict(cmd="bpm", value=124.0)]
        st = rx.state()
        assert st["received"] == 5 and st["dropped"] == 2 and st["last_address"] == "/stage/bpm" and st["listening"]
        tx.close()
    finally:
        rx.stop()
    assert not rx.state()["listening"]


def test_osc_in_coalesces_a_fader_storm_and_rate_limits():
    sink, port = Sink(), free_port()
    rx = osc.OscIn(sink.submit, host="127.0.0.1", port=port, max_rate=200, burst=50)
    rx.start()
    try:
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for i in range(300):
            tx.sendto(osc.encode_message("/stage/set/layer/0/opacity", [i / 300]), ("127.0.0.1", port))
        assert wait(lambda: rx.state()["received"] >= 290)
        time.sleep(0.1)
        sets = [c for c in sink.cmds if c["cmd"] == "set"]
        assert 1 <= len(sets) < 100, "many values for one path become a few commands"
        assert wait(lambda: sink.cmds and sink.cmds[-1]["value"] == pytest.approx(299 / 300)), "the latest value wins"
        for i in range(400):
            tx.sendto(osc.encode_message("/stage/tap", []), ("127.0.0.1", port))
        assert wait(lambda: rx.state()["received"] >= 650)
        time.sleep(0.1)
        taps = [c for c in sink.cmds if c["cmd"] == "tap"]
        assert len(taps) < 400 and rx.state()["limited"] > 0
        tx.close()
    finally:
        rx.stop()


def test_osc_in_a_busy_port_is_an_error_in_the_state_not_a_crash():
    hold = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    hold.bind(("127.0.0.1", 0))
    port = hold.getsockname()[1]
    try:
        rx = osc.OscIn(Sink().submit, host="127.0.0.1", port=port)
        rx.start()
        st = rx.state()
        assert not st["listening"] and st["error"]
        rx.stop()
    finally:
        hold.close()


def test_osc_out_sends_beat_bar_bpm_audio_and_opacities_at_a_capped_rate():
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(2.0)
    port = rx.getsockname()[1]
    beat = [0.0]

    def live():
        return dict(clock=dict(bpm=120.0, beat=beat[0], beat_phase=beat[0] % 1, bar_phase=(beat[0] / 4) % 1, phrase_phase=0.0),
                    audio=dict(level=0.5, low=0.25, mid=0.125, high=0.0625, kick=1.0, snare=0.0, hat=0.0,
                               bands=[0.1 * i for i in range(8)]),
                    values={"layer/0/opacity": 1.0, "layer/1/opacity": 0.25, "comp/master": 1.0})
    tx = osc.OscOut(live, host="127.0.0.1", port=port, rate=20)
    tx.start()
    got, t0 = [], time.monotonic()
    try:
        while time.monotonic() - t0 < 1.0:
            beat[0] = (time.monotonic() - t0) * 8.0
            try:
                data, _ = rx.recvfrom(65535)
            except socket.timeout:
                break
            got.append((time.monotonic(), osc.decode_packet(data)))
    finally:
        tx.stop()
        rx.close()
    assert 12 <= len(got) <= 24, "about 20 bundles in a second"
    msgs = {a: v for _, pkt in got for a, v in pkt}
    assert msgs["/stage/clock/bpm"] == [120.0]
    assert msgs["/stage/audio/level"] == [0.5] and len(msgs["/stage/audio/bands"]) == 8
    assert msgs["/stage/layer/1/opacity"] == [0.25] and "/stage/layer/0/opacity" in msgs
    beats = [v[0] for _, pkt in got for a, v in pkt if a == "/stage/beat"]
    bars = [v[0] for _, pkt in got for a, v in pkt if a == "/stage/bar"]
    assert len(beats) >= 5 and beats == sorted(beats) and len(set(beats)) == len(beats), "one /stage/beat per new beat"
    assert bars and len(set(bars)) == len(bars)
    assert tx.state()["sent"] >= len(got) and tx.state()["errors"] == 0


def test_osc_out_to_nowhere_does_not_raise():
    live = dict(clock=dict(bpm=120.0, beat=1.0), audio=dict(level=0.5, bands=[0.1] * 8), values={"layer/0/opacity": 1.0})
    tx = osc.OscOut(lambda: live, host="127.0.0.1", port=free_port(), rate=60)
    tx.start()
    time.sleep(0.2)
    tx.stop()
    st = tx.state()
    assert st["sent"] >= 3, "bundles really went out to a port nobody listens on"
    assert st["sent"] + st["errors"] >= 3


# ------------------------------------------------------------------ the bridge: settings, live packet, restarts

class FakeSettings:
    def __init__(self, data=None):
        self.data = dict(data or {})

    def get(self, k, default=None):
        v = self.data.get(k)
        return default if v is None else v

    def update(self, **kw):
        self.data.update(kw)
        return True


def test_bridge_is_off_by_default_and_reports_a_small_packet():
    b = osc.OscBridge(Sink().submit, lambda: {}, settings=FakeSettings())
    p = b.packet()
    assert p["enabled"] is False and p["in"]["enabled"] is False and p["out"]["enabled"] is False
    assert p["in"]["port"] == 9000 and p["in"]["received"] == 0 and p["in"]["dropped"] == 0 and p["in"]["last_address"] is None
    b.close()


def test_bridge_command_persists_and_starts_and_stops_live():
    sink, port, st = Sink(), free_port(), FakeSettings()
    b = osc.OscBridge(sink.submit, lambda: {}, settings=st)
    try:
        b.command(dict(cmd="osc_settings", in_enabled=True, in_port=port))
        assert st.data["osc"]["in_enabled"] is True and st.data["osc"]["in_port"] == port
        assert b.packet()["in"]["listening"] and b.packet()["enabled"]
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        tx.sendto(osc.encode_message("/stage/tap", []), ("127.0.0.1", port))
        assert wait(lambda: sink.cmds == [dict(cmd="tap")])
        tx.close()
        b.command(dict(cmd="osc_settings", in_enabled=False))
        assert not b.packet()["in"]["listening"]
        with pytest.raises(ValueError):
            b.command(dict(cmd="osc_settings", in_port=-1))
    finally:
        b.close()


def test_command_line_port_turns_osc_in_on_for_this_run_without_saving_it():
    sink, port, st = Sink(), free_port(), FakeSettings()
    b = osc.OscBridge(sink.submit, lambda: {}, settings=st, in_port_override=port)
    try:
        assert b.packet()["in"]["listening"] and b.packet()["in"]["port"] == port
        assert "osc" not in st.data
    finally:
        b.close()


def test_packet_from_settings_without_a_bridge():
    p = osc.packet_from_settings(dict(in_enabled=True, in_port=7000))
    assert p["enabled"] is True and p["in"]["port"] == 7000 and p["in"]["listening"] is False


# ------------------------------------------------------------------ through the engine

def test_engine_osc_settings_without_a_bridge_are_saved_and_in_the_live_packet(tmp_path):
    from stage.engine import Engine
    lib = tmp_path / "lib"
    (lib / "clips").mkdir(parents=True)
    eng = Engine(lib, tmp_path / "state")
    try:
        assert eng.live()["osc"]["enabled"] is False
        eng.submit(dict(cmd="osc_settings", out_enabled=True, out_port=7777))
        eng.submit(dict(cmd="osc_settings", out_port=0))
        eng.frame(0.016)
        live = eng.live()
        assert live["osc"]["out"]["enabled"] is True and live["osc"]["out"]["port"] == 7777
        assert any(e["cmd"] == "osc_settings" for e in live["errors"])
        assert eng.settings.get("osc")["out_port"] == 7777
    finally:
        eng.close()


def test_engine_with_a_bridge_listens_and_osc_commands_reach_the_engine(tmp_path):
    from stage.engine import Engine
    lib = tmp_path / "lib"
    (lib / "clips").mkdir(parents=True)
    eng = Engine(lib, tmp_path / "state")
    port = free_port()
    try:
        b = osc.OscBridge(eng.submit, eng.live, settings=eng.settings, deck_info=lambda: (eng.comp.deck, len(eng.comp.decks)))
        eng.attach_osc(b)
        eng.submit(dict(cmd="osc_settings", in_enabled=True, in_port=port))
        eng.frame(0.016)
        assert eng.live()["osc"]["in"]["listening"]
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        tx.sendto(osc.encode_message("/stage/set/comp/master", [0.25]), ("127.0.0.1", port))
        tx.sendto(osc.encode_message("/stage/bpm", [100.0]), ("127.0.0.1", port))
        tx.close()

        def landed():
            eng.frame(0.016)
            return eng.comp.bank.base("master") == pytest.approx(0.25) and abs(eng.live()["clock"]["bpm"] - 100.0) < 0.01
        assert wait(landed)
        assert eng.live()["osc"]["in"]["received"] == 2 and eng.live()["osc"]["in"]["last_address"] in ("/stage/bpm", "/stage/set/comp/master")
    finally:
        eng.close()
    assert b.rx is None, "closing the engine closes OSC"
