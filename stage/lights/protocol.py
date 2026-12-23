"""Art-Net 4 (ArtDmx) and E1.31 / sACN data packets: built and parsed here, standard library only.

Both are a fixed header in front of up to 512 channel bytes, so this needs no library. Written from the published
layouts: the Art-Net 4 specification (Art-Net(TM) Designed by and Copyright Artistic Licence) and ANSI E1.31 (ESTA).
The parsers are strict: one error type (DmxError) for anything that is not exactly a data packet.

    artdmx(universe, data, seq)                      universe = the 15-bit Port-Address, seq 1..255 (0 = not used)
    sacn(universe, data, seq, cid, name, priority)   universe 1..63999, always 512 channels, null start code
"""
import struct

ARTNET_PORT, SACN_PORT = 6454, 5568
ARTNET_ID, OP_DMX, ART_VERSION = b"Art-Net\x00", 0x5000, 14
ARTNET_MAX, SACN_MAX = 32767, 63999
ACN_ID = b"ASC-E1.17\x00\x00\x00"
SLOTS = 512
TERMINATED = 0x40                 # E1.31 options: this source has stopped sending the universe
SACN_LEN = 638


class DmxError(ValueError):
    """Not a valid packet."""


def artdmx(universe, data, seq=0):
    if not 0 <= universe <= ARTNET_MAX:
        raise DmxError("an Art-Net universe is 0 to 32767")
    data = bytes(data)
    if len(data) > SLOTS or not data:
        raise DmxError("1 to 512 channels")
    if len(data) % 2:
        data += b"\x00"                                  # the length is an even number
    return ARTNET_ID + struct.pack("<H", OP_DMX) + struct.pack(">HBBBBH", ART_VERSION, seq & 0xFF, 0, universe & 0xFF,
                                                               universe >> 8, len(data)) + data


def parse_artdmx(d):
    """(universe, sequence, channel bytes)."""
    if len(d) < 20 or d[:8] != ARTNET_ID:
        raise DmxError("not an Art-Net packet")
    if d[8] | d[9] << 8 != OP_DMX:
        raise DmxError("not ArtDmx")
    ver, seq, _phys, sub, net, n = struct.unpack(">HBBBBH", d[10:18])
    if ver < ART_VERSION:
        raise DmxError("an old Art-Net version")
    if net > 127 or not 2 <= n <= SLOTS or n % 2 or len(d) != 18 + n:
        raise DmxError("bad ArtDmx length or address")
    return net << 8 | sub, seq, bytes(d[18:])


def sacn(universe, data, seq, cid, name="EntheoLoom Stage", priority=100, terminated=False):
    if not 1 <= universe <= SACN_MAX:
        raise DmxError("an sACN universe is 1 to 63999")
    data = bytes(data)
    if len(data) > SLOTS:
        raise DmxError("at most 512 channels")
    src = name.encode("utf-8")[:63].decode("utf-8", "ignore").encode("utf-8").ljust(64, b"\x00")
    root = struct.pack(">HH", 0x10, 0) + ACN_ID + struct.pack(">HI", 0x7000 | SACN_LEN - 16, 4) + bytes(cid)
    framing = struct.pack(">HI", 0x7000 | SACN_LEN - 38, 2) + src + struct.pack(
        ">BHBBH", priority, 0, seq & 0xFF, TERMINATED if terminated else 0, universe)
    dmp = struct.pack(">HBBHHHB", 0x7000 | SACN_LEN - 115, 2, 0xA1, 0, 1, SLOTS + 1, 0)
    return root + framing + dmp + data.ljust(SLOTS, b"\x00")


def parse_sacn(d):
    """dict(universe, seq, priority, terminated, cid, name, data) of a data packet with a null start code."""
    n = len(d) - 126
    if not 0 <= n <= SLOTS or d[:4] != b"\x00\x10\x00\x00" or d[4:16] != ACN_ID:
        raise DmxError("not an ACN packet")
    if struct.unpack(">HI", d[16:22]) != (0x7000 | len(d) - 16, 4) or \
            struct.unpack(">HI", d[38:44]) != (0x7000 | len(d) - 38, 2):
        raise DmxError("not an E1.31 data packet")
    if struct.unpack(">HBBHHHB", d[115:126]) != (0x7000 | len(d) - 115, 2, 0xA1, 0, 1, n + 1, 0):
        raise DmxError("bad DMP layer or start code")
    pri, _sync, seq, opt, uni = struct.unpack(">BHBBH", d[108:115])
    if pri > 200 or not 1 <= uni <= SACN_MAX:
        raise DmxError("bad priority or universe")
    return dict(universe=uni, seq=seq, priority=pri, terminated=bool(opt & TERMINATED), cid=bytes(d[22:38]),
                name=bytes(d[44:108]).split(b"\x00")[0].decode("utf-8", "replace"), data=bytes(d[126:]))


def multicast_address(universe):
    return f"239.255.{universe >> 8}.{universe & 0xFF}"
