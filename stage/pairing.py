"""Phone pairing helpers: pure-Python ISO/IEC 18004 QR encoder, terminal & projector rendering,
LAN address selection, token redaction and thread-safe pairing state.

Standard library only (Pillow is used optionally when drawing a caption below the projector QR;
if absent, the crisp RGBA QR card still renders with no dependencies).
"""
import ipaddress
import socket
import sys
import threading

# ------------------------------------------------------------------ ISO/IEC 18004 tables (Versions 1..10, EC Level L)
# (ec_codewords_per_block, group1_blocks, group1_data_cw, group2_blocks, group2_data_cw)
_VERSION_L = {
    1: (7, 1, 19, 0, 0),
    2: (10, 1, 34, 0, 0),
    3: (15, 1, 55, 0, 0),
    4: (20, 1, 80, 0, 0),
    5: (26, 1, 108, 0, 0),
    6: (18, 2, 68, 0, 0),
    7: (20, 2, 78, 0, 0),
    8: (24, 2, 97, 0, 0),
    9: (30, 2, 116, 0, 0),
    10: (18, 2, 68, 2, 69),
}

_ALIGN_POSITIONS = {
    1: (),
    2: (6, 18),
    3: (6, 22),
    4: (6, 26),
    5: (6, 30),
    6: (6, 34),
    7: (6, 22, 38),
    8: (6, 24, 42),
    9: (6, 26, 46),
    10: (6, 28, 50),
}

# GF(256) with primitive polynomial 0x11D (x^8 + x^4 + x^3 + x^2 + 1)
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

_MASKS = (
    lambda r, c: (r + c) % 2 == 0,
    lambda r, c: r % 2 == 0,
    lambda r, c: c % 3 == 0,
    lambda r, c: (r + c) % 3 == 0,
    lambda r, c: (r // 2 + c // 3) % 2 == 0,
    lambda r, c: (r * c) % 2 + (r * c) % 3 == 0,
    lambda r, c: ((r * c) % 2 + (r * c) % 3) % 2 == 0,
    lambda r, c: ((r + c) % 2 + (r * c) % 3) % 2 == 0,
)


def _gf_mul(a, b):
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_generator(degree):
    """Generator polynomial coefficients (highest degree first, leading 1 omitted? No, kept as [1, ...])."""
    poly = [1]
    for i in range(degree):
        root = _GF_EXP[i]
        nxt = [0] * (len(poly) + 1)
        for j, coef in enumerate(poly):
            nxt[j] ^= coef
            nxt[j + 1] ^= _gf_mul(coef, root)
        poly = nxt
    return poly


def _rs_remainder(data, ec_count):
    gen = _rs_generator(ec_count)
    rem = list(data) + [0] * ec_count
    for i in range(len(data)):
        factor = rem[i]
        if factor != 0:
            for j in range(1, len(gen)):
                rem[i + j] ^= _gf_mul(gen[j], factor)
    return rem[len(data):]


def _pick_version(byte_len):
    if byte_len <= 0:
        raise ValueError("QR payload must not be empty")
    for ver, (_ec, g1b, g1d, g2b, g2d) in _VERSION_L.items():
        total_data = g1b * g1d + g2b * g2d
        count_bits = 8 if ver <= 9 else 16
        cap = (total_data * 8 - 4 - count_bits) // 8
        if byte_len <= cap:
            return ver, total_data
    raise ValueError(f"QR payload too long ({byte_len} bytes; maximum is 271)")


def _encode_data_codewords(payload, ver, total_data):
    bits = []

    def push(val, width):
        for sh in range(width - 1, -1, -1):
            bits.append((val >> sh) & 1)

    push(0b0100, 4)                                    # Byte mode indicator
    push(len(payload), 8 if ver <= 9 else 16)          # Character count indicator
    for b in payload:
        push(b, 8)
    cap_bits = total_data * 8
    term = min(4, cap_bits - len(bits))
    bits.extend([0] * term)
    while len(bits) % 8:
        bits.append(0)
    cws = []
    for i in range(0, len(bits), 8):
        v = 0
        for bit in bits[i:i + 8]:
            v = (v << 1) | bit
        cws.append(v)
    pad = (0xEC, 0x11)
    pi = 0
    while len(cws) < total_data:
        cws.append(pad[pi & 1])
        pi += 1
    return cws


def _interleave_blocks(data_cws, ver):
    ec_count, g1b, g1d, g2b, g2d = _VERSION_L[ver]
    spec = [g1d] * g1b + [g2d] * g2b
    data_blocks, ec_blocks = [], []
    pos = 0
    for dlen in spec:
        blk = data_cws[pos:pos + dlen]
        pos += dlen
        data_blocks.append(blk)
        ec_blocks.append(_rs_remainder(blk, ec_count))
    out = []
    max_d = max(spec)
    for i in range(max_d):
        for blk in data_blocks:
            if i < len(blk):
                out.append(blk[i])
    for i in range(ec_count):
        for blk in ec_blocks:
            out.append(blk[i])
    return out


def _bch(val, shift, poly, width):
    rem = val << shift
    while rem.bit_length() >= width:
        rem ^= poly << (rem.bit_length() - width)
    return (val << shift) | rem


def _format_bits(mask_id):
    # EC Level L = 0b01
    raw = (0b01 << 3) | (mask_id & 0x7)
    return _bch(raw, 10, 0x537, 11) ^ 0x5412


def _version_bits(ver):
    return _bch(ver, 12, 0x1F25, 13)


def _draw_function_patterns(ver):
    n = 17 + 4 * ver
    grid = [[False] * n for _ in range(n)]
    func = [[False] * n for _ in range(n)]

    def put(r, c, dark):
        if 0 <= r < n and 0 <= c < n:
            grid[r][c] = bool(dark)
            func[r][c] = True

    # Three 7x7 finder patterns with 1-module light separators
    for fr, fc in ((0, 0), (0, n - 7), (n - 7, 0)):
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = fr + dr, fc + dc
                if 0 <= r < n and 0 <= c < n:
                    in_outer = 0 <= dr <= 6 and 0 <= dc <= 6
                    on_border = dr in (0, 6) or dc in (0, 6)
                    in_core = 2 <= dr <= 4 and 2 <= dc <= 4
                    put(r, c, in_outer and (on_border or in_core))

    # Timing patterns (row 6 and column 6)
    for i in range(8, n - 8):
        dark = (i % 2 == 0)
        put(6, i, dark)
        put(i, 6, dark)

    # Alignment patterns (Versions 2..10): skip only the three finder-overlapping corners
    align = _ALIGN_POSITIONS[ver]
    finder_corners = {(align[0], align[0]), (align[0], align[-1]), (align[-1], align[0])} if align else set()
    for ar in align:
        for ac in align:
            if (ar, ac) in finder_corners:
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    dark = max(abs(dr), abs(dc)) != 1
                    put(ar + dr, ac + dc, dark)

    # Reserve format info strips (filled once mask is chosen) and set dark module
    fmt_coords = (
        [(8, i) for i in range(9) if i != 6]
        + [(i, 8) for i in range(7, -1, -1) if i != 6]
        + [(n - 1 - i, 8) for i in range(7)]
        + [(8, n - 8 + i) for i in range(8)]
    )
    for r, c in fmt_coords:
        func[r][c] = True
    put(4 * ver + 9, 8, True)

    # Version info (Versions 7..10)
    if ver >= 7:
        vb = _version_bits(ver)
        for i in range(18):
            dark = bool((vb >> i) & 1)
            r, c = i // 3, n - 11 + (i % 3)
            put(r, c, dark)
            put(c, r, dark)

    return grid, func


def _place_codewords(grid, func, codewords):
    n = len(grid)
    bits = []
    for cw in codewords:
        for sh in range(7, -1, -1):
            bits.append(bool((cw >> sh) & 1))
    bi = 0
    col = n - 1
    up = True
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(n - 1, -1, -1) if up else range(n)
        for r in rows:
            for c in (col, col - 1):
                if not func[r][c]:
                    grid[r][c] = bits[bi] if bi < len(bits) else False
                    bi += 1
        col -= 2
        up = not up


def _write_format(grid, mask_id):
    n = len(grid)
    fb = _format_bits(mask_id)
    fmt1 = [(8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
            (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8)]
    fmt2 = [(n - 1, 8), (n - 2, 8), (n - 3, 8), (n - 4, 8), (n - 5, 8), (n - 6, 8), (n - 7, 8),
            (8, n - 8), (8, n - 7), (8, n - 6), (8, n - 5), (8, n - 4), (8, n - 3), (8, n - 2), (8, n - 1)]
    for i in range(15):
        dark = bool((fb >> (14 - i)) & 1)
        r1, c1 = fmt1[i]
        r2, c2 = fmt2[i]
        grid[r1][c1] = dark
        grid[r2][c2] = dark


def _penalty(grid):
    """ISO/IEC 18004 mask penalty score (rules 1..4) so phones scan reliably."""
    n = len(grid)
    score = 0
    # Rule 1: 5+ consecutive same-color modules in rows and columns
    for r in range(n):
        row = grid[r]
        run = 1
        for c in range(1, n):
            if row[c] == row[c - 1]:
                run += 1
                if run == 5:
                    score += 3
                elif run > 5:
                    score += 1
            else:
                run = 1
    for c in range(n):
        run = 1
        for r in range(1, n):
            if grid[r][c] == grid[r - 1][c]:
                run += 1
                if run == 5:
                    score += 3
                elif run > 5:
                    score += 1
            else:
                run = 1
    # Rule 2: 2x2 blocks of same color
    for r in range(n - 1):
        r0, r1 = grid[r], grid[r + 1]
        for c in range(n - 1):
            v = r0[c]
            if v == r0[c + 1] == r1[c] == r1[c + 1]:
                score += 3
    # Rule 3: finder-like 1:1:3:1:1 patterns with 4 light modules on either side
    p1 = (True, False, True, True, True, False, True, False, False, False, False)
    p2 = (False, False, False, False, True, False, True, True, True, False, True)
    for r in range(n):
        row = grid[r]
        for c in range(n - 10):
            seg = tuple(row[c:c + 11])
            if seg == p1 or seg == p2:
                score += 40
    for c in range(n):
        for r in range(n - 10):
            seg = tuple(grid[r + k][c] for k in range(11))
            if seg == p1 or seg == p2:
                score += 40
    # Rule 4: dark/light balance
    dark = sum(1 for row in grid for v in row if v)
    pct = (dark * 100) / (n * n)
    score += int(abs(pct - 50) // 5) * 10
    return score


def encode_qr(text):
    """Encode `text` (UTF-8 string, 1..271 bytes) as a QR code boolean matrix (True = dark module)."""
    if not isinstance(text, str):
        raise ValueError("QR payload must be text")
    payload = text.encode("utf-8")
    ver, total_data = _pick_version(len(payload))
    data_cws = _encode_data_codewords(payload, ver, total_data)
    codewords = _interleave_blocks(data_cws, ver)
    base, func = _draw_function_patterns(ver)
    _place_codewords(base, func, codewords)

    n = len(base)
    best_grid, best_score = None, None
    for mask_id, mfn in enumerate(_MASKS):
        cand = [
            [base[r][c] ^ (mfn(r, c) if not func[r][c] else False) for c in range(n)]
            for r in range(n)
        ]
        _write_format(cand, mask_id)
        sc = _penalty(cand)
        if best_score is None or sc < best_score:
            best_score, best_grid = sc, cand
    return best_grid


# ------------------------------------------------------------------ terminal & projector rendering
def render_ascii(matrix, quiet=2, compact=True, invert=True):
    """Render a QR boolean matrix for terminal display.

    `compact=True` uses Unicode half-blocks (2 rows per text line). `invert=True` paints light
    modules as bright blocks so dark-background terminals display a scannable white-card QR.
    """
    n = len(matrix)
    q = max(0, int(quiet))
    full_w = n + 2 * q
    padded = [[False] * full_w for _ in range(q)]
    for row in matrix:
        padded.append([False] * q + list(row) + [False] * q)
    padded.extend([[False] * full_w for _ in range(q)])

    if not compact:
        on_ch, off_ch = ("  ", "##") if invert else ("##", "  ")
        return "\n".join("".join(on_ch if cell else off_ch for cell in row) for row in padded)

    lines = []
    h = len(padded)
    for r in range(0, h, 2):
        top = padded[r]
        bot = padded[r + 1] if r + 1 < h else [False] * full_w
        chars = []
        for t, b in zip(top, bot):
            # When invert=True, a light module (False) is lit (white foreground on dark terminal)
            tl = (not t) if invert else t
            bl = (not b) if invert else b
            if tl and bl:
                chars.append("█")
            elif tl and not bl:
                chars.append("▀")
            elif not tl and bl:
                chars.append("▄")
            else:
                chars.append(" ")
        lines.append("".join(chars))
    return "\n".join(lines)


def _supports_unicode(stream):
    enc = getattr(stream, "encoding", None) or ""
    return "utf" in enc.lower()


def terminal_qr(url, stream=None, quiet=2):
    """Render a scannable QR code of `url` for a terminal stream (Unicode half-blocks on UTF-8, ASCII fallback)."""
    matrix = encode_qr(url)
    compact = _supports_unicode(sys.stdout if stream is None else stream)
    return render_ascii(matrix, quiet=quiet, compact=compact, invert=True)


def _draw_caption(w, h, rgba, label):
    """Optional caption bar below the QR card using Pillow; falls back to the plain QR card."""
    if not label:
        return w, h, rgba
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return w, h, rgba
    font = None
    for name in ("consola.ttf", "DejaVuSansMono.ttf", "arial.ttf"):
        try:
            font = ImageFont.truetype(name, 18)
            break
        except Exception:
            continue
    if font is None:
        try:
            font = ImageFont.load_default(size=18)
        except Exception:
            font = ImageFont.load_default()
    qr_img = Image.frombytes("RGBA", (w, h), rgba)
    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    box = probe.textbbox((0, 0), label, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    pad = 12
    out_w = max(w, tw + 2 * pad)
    bar_h = th + 2 * pad
    out_h = h + bar_h
    canvas = Image.new("RGBA", (out_w, out_h), (255, 255, 255, 255))
    canvas.paste(qr_img, ((out_w - w) // 2, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, h, out_w - 1, out_h - 1), fill=(18, 20, 26, 245))
    draw.text(((out_w - tw) // 2, h + pad - box[1]), label, font=font, fill=(245, 247, 250, 255))
    return out_w, out_h, canvas.tobytes()


def qr_image(url, label=None, module_px=8, quiet=4):
    """Render `url` as an RGBA image `(width, height, bytes)` suitable for `stage.overlay.OverlayPainter`."""
    matrix = encode_qr(url)
    n = len(matrix)
    q = max(1, int(quiet))
    px = max(2, int(module_px))
    side = (n + 2 * q) * px
    dark = b"\x00\x00\x00\xff"
    light = b"\xff\xff\xff\xff"
    light_row = light * side
    buf = bytearray()
    for _ in range(q * px):
        buf.extend(light_row)
    border = light * (q * px)
    for row in matrix:
        line = bytearray(border)
        for cell in row:
            line.extend((dark if cell else light) * px)
        line.extend(border)
        for _ in range(px):
            buf.extend(line)
    for _ in range(q * px):
        buf.extend(light_row)
    return _draw_caption(side, side, bytes(buf), label)


def overlay_label(host, port):
    """A safe projector caption for the pairing QR overlay: never includes any token."""
    return f"Scan to control · {host}:{port}"


# ------------------------------------------------------------------ LAN address selection
def _lan_rank(addr):
    """Lower rank = better address for a phone on the same Wi-Fi/hotspot; None = unusable."""
    try:
        ip = ipaddress.IPv4Address(addr)
    except ValueError:
        return None
    if ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast:
        return None
    octets = ip.packed
    if octets[0] == 192 and octets[1] == 168:
        return 1
    if octets[0] == 10:
        return 2
    if octets[0] == 172 and 16 <= octets[1] <= 31:
        return 3
    if ip.is_private:
        return 4
    return 5


def _primary_route_address():
    """The OS's default-route local IPv4 address (no packet is sent by UDP connect)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
    except OSError:
        return None


def discover_lan_addresses():
    """Best-effort list of this machine's non-loopback IPv4 addresses."""
    found = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.add(info[4][0])
    except OSError:
        pass
    primary = _primary_route_address()
    if primary:
        found.add(primary)
    return sorted(a for a in found if _lan_rank(a) is not None), primary


def pick_lan_address(addresses=None, primary=None):
    """Pick the best IPv4 address for a phone on the LAN (prefers the default route, then 192.168/10/172.16)."""
    if addresses is None:
        addresses, detected_primary = discover_lan_addresses()
        if primary is None:
            primary = detected_primary
    if primary and _lan_rank(primary) is not None:
        return primary
    ranked = []
    for a in addresses:
        rank = _lan_rank(a)
        if rank is not None:
            ranked.append((rank, a))
    if not ranked:
        return None
    ranked.sort()
    return ranked[0][1]


# ------------------------------------------------------------------ log token redaction
def redact_token(text, token=None):
    """Scrub `token` and any `?k=...` / `&k=...` query token from a log string."""
    s = str(text)
    if token:
        s = s.replace(token, "[REDACTED]")
    for prefix in ("?k=", "&k="):
        start = 0
        while True:
            idx = s.find(prefix, start)
            if idx < 0:
                break
            val_start = idx + len(prefix)
            end = val_start
            while end < len(s) and s[end] not in "& \t\r\n\"'<>#)":
                end += 1
            s = s[:val_start] + "[REDACTED]" + s[end:]
            start = val_start + len("[REDACTED]")
    return s


# ------------------------------------------------------------------ PairingState
class PairingState:
    """Thread-safe pairing state shared between StageServer and the projector render loop."""

    def __init__(self, overlay=False):
        self._lock = threading.Lock()
        self._overlay = bool(overlay)
        self._token_version = 1

    @property
    def overlay(self):
        with self._lock:
            return self._overlay

    @property
    def token_version(self):
        with self._lock:
            return self._token_version

    def set_overlay(self, on):
        with self._lock:
            self._overlay = bool(on)
            return self._overlay

    def toggle_overlay(self):
        with self._lock:
            self._overlay = not self._overlay
            return self._overlay

    def bump_version(self):
        with self._lock:
            self._token_version += 1
            return self._token_version

    def snapshot(self, host, port, lan_host=None):
        """JSON-safe pairing state for `/api/pairing`. Never contains a token."""
        lan_enabled = host not in ("127.0.0.1", "localhost", "::1")
        shown_host = lan_host if (lan_enabled and lan_host) else ("127.0.0.1" if host in ("0.0.0.0", "") else host)
        url_host = f"[{shown_host}]" if ":" in shown_host and not shown_host.startswith("[") else shown_host
        with self._lock:
            return dict(
                overlay=self._overlay,
                token_version=self._token_version,
                lan_enabled=lan_enabled,
                lan_host=lan_host if lan_enabled else None,
                host=host,
                port=int(port),
                display_url=f"http://{url_host}:{int(port)}/",
            )
