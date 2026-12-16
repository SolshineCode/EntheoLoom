"""Tests for stage.pairing: pure-Python QR encoder (ISO/IEC 18004 verification), terminal/RGBA rendering,
LAN address selection, token redaction and PairingState."""
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import pairing  # noqa: E402


# ------------------------------------------------------------------ QR decoder helper (independent check)
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _gf_mul(a, b):
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_syndrome_ok(codewords, ec_count):
    """True when every Reed-Solomon syndrome s_0 .. s_{ec_count-1} is zero over GF(256)."""
    for i in range(ec_count):
        alpha_i = _GF_EXP[i]
        acc = 0
        for cw in codewords:
            acc = _gf_mul(acc, alpha_i) ^ cw
        if acc != 0:
            return False
    return True


def _bch_remainder(val, poly, width):
    while val.bit_length() >= width:
        val ^= poly << (val.bit_length() - width)
    return val


def _mask_fn(mask_id):
    return [
        lambda r, c: (r + c) % 2 == 0,
        lambda r, c: r % 2 == 0,
        lambda r, c: c % 3 == 0,
        lambda r, c: (r + c) % 3 == 0,
        lambda r, c: (r // 2 + c // 3) % 2 == 0,
        lambda r, c: (r * c) % 2 + (r * c) % 3 == 0,
        lambda r, c: ((r * c) % 2 + (r * c) % 3) % 2 == 0,
        lambda r, c: ((r + c) % 2 + (r * c) % 3) % 2 == 0,
    ][mask_id]


def _decode_qr_byte_mode(matrix):
    """Independent ISO/IEC 18004 verifier & Byte-mode decoder for Versions 1..10, EC level L."""
    n = len(matrix)
    assert all(len(row) == n for row in matrix)
    assert (n - 17) % 4 == 0
    ver = (n - 17) // 4
    assert 1 <= ver <= 10

    # Read format info copy 1 (top-left) and copy 2 (split bottom-left / top-right)
    fmt1_coords = [(8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
                   (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8)]
    fmt2_coords = [(n - 1, 8), (n - 2, 8), (n - 3, 8), (n - 4, 8), (n - 5, 8), (n - 6, 8), (n - 7, 8),
                   (8, n - 8), (8, n - 7), (8, n - 6), (8, n - 5), (8, n - 4), (8, n - 3), (8, n - 2), (8, n - 1)]
    f1 = 0
    for r, c in fmt1_coords:
        f1 = (f1 << 1) | int(matrix[r][c])
    f2 = 0
    for r, c in fmt2_coords:
        f2 = (f2 << 1) | int(matrix[r][c])
    assert f1 == f2, "format info copies disagree"
    unmasked_fmt = f1 ^ 0x5412
    assert _bch_remainder(unmasked_fmt, 0x537, 11) == 0, "format BCH(15,5) check failed"
    ec_bits = (unmasked_fmt >> 13) & 0x3
    mask_id = (unmasked_fmt >> 10) & 0x7
    assert ec_bits == 0b01, "expected EC level L (01)"

    # Version info check for versions >= 7
    if ver >= 7:
        v1 = 0
        for i in range(18):
            r = i // 3
            c = n - 11 + (i % 3)
            if matrix[r][c]:
                v1 |= 1 << i
        v2 = 0
        for i in range(18):
            r = n - 11 + (i % 3)
            c = i // 3
            if matrix[r][c]:
                v2 |= 1 << i
        assert v1 == v2, "version info copies disagree"
        assert (v1 >> 12) == ver
        assert _bch_remainder(v1, 0x1F25, 13) == 0, "version BCH(18,6) check failed"

    # Build function-module map independently
    func = [[False] * n for _ in range(n)]
    for fr, fc in ((0, 0), (0, n - 7), (n - 7, 0)):
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = fr + dr, fc + dc
                if 0 <= r < n and 0 <= c < n:
                    func[r][c] = True
    for i in range(n):
        func[6][i] = True
        func[i][6] = True
    for r, c in fmt1_coords + fmt2_coords:
        func[r][c] = True
    func[4 * ver + 9][8] = True
    assert matrix[4 * ver + 9][8] is True, "dark module must be True"
    align = pairing._ALIGN_POSITIONS[ver]
    finder_corners = {(align[0], align[0]), (align[0], align[-1]), (align[-1], align[0])} if align else set()
    for ar in align:
        for ac in align:
            if (ar, ac) in finder_corners:
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    expected = max(abs(dr), abs(dc)) != 1
                    assert matrix[ar + dr][ac + dc] is expected, f"missing alignment pattern at ({ar}, {ac})"
                    func[ar + dr][ac + dc] = True
    if ver >= 7:
        for i in range(18):
            func[i // 3][n - 11 + (i % 3)] = True
            func[n - 11 + (i % 3)][i // 3] = True

    # Extract bits in QR zigzag order
    mfn = _mask_fn(mask_id)
    bits = []
    col = n - 1
    up = True
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(n - 1, -1, -1) if up else range(n)
        for r in rows:
            for c in (col, col - 1):
                if not func[r][c]:
                    b = bool(matrix[r][c]) ^ mfn(r, c)
                    bits.append(1 if b else 0)
        col -= 2
        up = not up

    total_cw = len(bits) // 8
    raw_cws = []
    for i in range(total_cw):
        val = 0
        for b in bits[i * 8:(i + 1) * 8]:
            val = (val << 1) | b
        raw_cws.append(val)

    # De-interleave blocks for Version ver EC Level L
    ec_per_block, g1_blocks, g1_data, g2_blocks, g2_data = pairing._VERSION_L[ver]
    blocks_spec = [g1_data] * g1_blocks + [g2_data] * g2_blocks
    data_blocks = [[] for _ in blocks_spec]
    ec_blocks = [[] for _ in blocks_spec]
    idx = 0
    max_data = max(blocks_spec)
    for pos in range(max_data):
        for bi, dlen in enumerate(blocks_spec):
            if pos < dlen:
                data_blocks[bi].append(raw_cws[idx])
                idx += 1
    for pos in range(ec_per_block):
        for bi in range(len(blocks_spec)):
            ec_blocks[bi].append(raw_cws[idx])
            idx += 1

    # Verify RS syndromes on every block
    for bi in range(len(blocks_spec)):
        assert _rs_syndrome_ok(data_blocks[bi] + ec_blocks[bi], ec_per_block), f"RS check failed on block {bi}"

    # Reconstruct bitstream from data blocks and decode Byte mode
    dbits = []
    for blk in data_blocks:
        for cw in blk:
            for sh in range(7, -1, -1):
                dbits.append((cw >> sh) & 1)

    def read_int(start, length):
        v = 0
        for b in dbits[start:start + length]:
            v = (v << 1) | b
        return v

    mode = read_int(0, 4)
    assert mode == 0b0100, f"expected byte mode 0100, got {mode:04b}"
    count_bits = 8 if ver <= 9 else 16
    length = read_int(4, count_bits)
    pos = 4 + count_bits
    out = bytearray()
    for _ in range(length):
        out.append(read_int(pos, 8))
        pos += 8
    return out.decode("utf-8")


# ------------------------------------------------------------------ QR encoder tests
@pytest.mark.parametrize("text", [
    "http://192.168.1.5:8770/?k=abc",
    "http://192.168.1.42:8770/?phone=1&k=AbCdEfGhIjKlMnOpQrStUvWxYz012345",
    "http://10.0.0.15:8770/?phone=1&k=" + "X" * 40,
    "http://172.16.0.99:8770/?phone=1&k=" + "a1B2c3D4" * 16,      # multi-block version >= 7 (tests BCH version info + interleaving)
    "http://192.168.43.1:8770/?phone=1&k=" + "Z" * 200,           # version 10 (16-bit byte count)
])
def test_qr_roundtrip_iso18004(text):
    matrix = pairing.encode_qr(text)
    assert _decode_qr_byte_mode(matrix) == text


def test_qr_finder_and_timing_patterns():
    m = pairing.encode_qr("http://192.168.1.2:8770/?k=tok")
    n = len(m)
    # 7x7 finder outer border must all be dark at top-left, top-right, bottom-left
    for fr, fc in ((0, 0), (0, n - 7), (n - 7, 0)):
        for i in range(7):
            assert m[fr][fc + i] is True
            assert m[fr + 6][fc + i] is True
            assert m[fr + i][fc] is True
            assert m[fr + i][fc + 6] is True
        # inner 3x3 solid dark
        for r in range(fr + 2, fr + 5):
            for c in range(fc + 2, fc + 5):
                assert m[r][c] is True
    # timing patterns alternate dark/light on row 6 and col 6
    for i in range(8, n - 8):
        assert m[6][i] is (i % 2 == 0)
        assert m[i][6] is (i % 2 == 0)


def test_qr_rejects_empty_or_oversized_payload():
    with pytest.raises(ValueError):
        pairing.encode_qr("")
    with pytest.raises(ValueError):
        pairing.encode_qr("x" * 300)


# ------------------------------------------------------------------ terminal & RGBA rendering
def test_render_ascii_compact_and_plain():
    m = pairing.encode_qr("http://192.168.1.10:8770/?k=tok123")
    compact = pairing.render_ascii(m, quiet=2, compact=True)
    lines = compact.splitlines()
    expected_rows = (len(m) + 4 + 1) // 2
    assert len(lines) == expected_rows
    assert set("".join(lines)) <= {" ", "▀", "▄", "█"}

    plain = pairing.render_ascii(m, quiet=2, compact=False)
    plines = plain.splitlines()
    assert len(plines) == len(m) + 4
    assert all(ord(ch) < 128 for ch in plain)


def test_terminal_qr_respects_stream_encoding():
    class FakeStream:
        def __init__(self, encoding):
            self.encoding = encoding

    utf8_qr = pairing.terminal_qr("http://192.168.1.10:8770/?k=tok", stream=FakeStream("utf-8"))
    assert any(ch in utf8_qr for ch in ("█", "▀", "▄"))

    ascii_qr = pairing.terminal_qr("http://192.168.1.10:8770/?k=tok", stream=FakeStream("cp1252"))
    assert all(ord(ch) < 128 for ch in ascii_qr)


def test_qr_image_rgba_dimensions_and_pure_fallback(monkeypatch):
    url = "http://192.168.1.10:8770/?phone=1&k=secret123"
    res = pairing.qr_image(url, label="192.168.1.10:8770", module_px=4, quiet=2)
    assert res is not None
    w, h, data = res
    assert w > 0 and h > 0 and len(data) == w * h * 4
    # Must contain both white (255) and black (0) pixel values
    assert b"\x00\x00\x00\xff" in data and b"\xff\xff\xff\xff" in data

    # Even without Pillow, qr_image must still produce a valid RGBA QR image
    monkeypatch.setattr(pairing, "_draw_caption", lambda w, h, data, label: (w, h, data))
    res2 = pairing.qr_image(url, label="192.168.1.10:8770", module_px=4, quiet=2)
    w2, h2, d2 = res2
    assert w2 == h2 and len(d2) == w2 * h2 * 4


# ------------------------------------------------------------------ LAN address selection
def test_pick_lan_address_prefers_private_and_skips_loopback_apipa():
    assert pairing.pick_lan_address(["127.0.0.1", "169.254.10.2", "0.0.0.0"]) is None
    assert pairing.pick_lan_address(["169.254.1.1", "10.0.0.5", "192.168.1.20"]) == "192.168.1.20"
    assert pairing.pick_lan_address(["172.16.0.5", "10.1.2.3"]) == "10.1.2.3"
    assert pairing.pick_lan_address(["203.0.113.5", "172.20.10.4"]) == "172.20.10.4"
    # Preferred primary route wins when valid private/routable address
    assert pairing.pick_lan_address(["192.168.56.1", "10.0.0.42"], primary="10.0.0.42") == "10.0.0.42"
    # Loopback/APIPA primary is ignored
    assert pairing.pick_lan_address(["192.168.1.9"], primary="127.0.0.1") == "192.168.1.9"


# ------------------------------------------------------------------ token redaction & PairingState
def test_redact_token_strips_raw_and_query_tokens():
    tok = "super-secret-token-xyz"
    assert tok not in pairing.redact_token(f"GET /?phone=1&k={tok} HTTP/1.1", tok)
    assert "[REDACTED]" in pairing.redact_token(f"http://192.168.1.5:8770/?k={tok}", tok)
    assert "k=[REDACTED]" in pairing.redact_token("GET /?k=otherToken123&phone=1", None)
    assert pairing.redact_token("ordinary message without secret", tok) == "ordinary message without secret"


def test_pairing_state_lifecycle_and_no_token_in_snapshot():
    st = pairing.PairingState(overlay=False)
    assert st.overlay is False and st.token_version == 1
    assert st.toggle_overlay() is True
    assert st.overlay is True
    st.set_overlay(False)
    assert st.overlay is False
    v = st.bump_version()
    assert v == 2 and st.token_version == 2
    snap = st.snapshot(host="0.0.0.0", port=8770, lan_host="192.168.1.42")
    raw = json.dumps(snap)
    assert snap["lan_enabled"] is True
    assert snap["lan_host"] == "192.168.1.42"
    assert snap["display_url"] == "http://192.168.1.42:8770/"
    assert "k=" not in raw and "token" not in raw.replace("token_version", "")


def test_pairing_state_snapshot_brackets_ipv6_hosts():
    st = pairing.PairingState()
    assert st.snapshot("::1", 8770)["display_url"] == "http://[::1]:8770/"
    assert st.snapshot("fe80::1", 8770)["display_url"] == "http://[fe80::1]:8770/"
    assert st.snapshot("[::1]", 8770)["display_url"] == "http://[::1]:8770/"
