"""QR Code specification helpers (versions 1-40, all EC levels and masks)."""
from __future__ import annotations

import numpy as np
import qrcode
from qrcode import base as qbase, util as qutil

EC_CHARS = ["L", "M", "Q", "H"]
EC_CONST = {
    "L": qrcode.constants.ERROR_CORRECT_L,
    "M": qrcode.constants.ERROR_CORRECT_M,
    "Q": qrcode.constants.ERROR_CORRECT_Q,
    "H": qrcode.constants.ERROR_CORRECT_H,
}
# 2-bit EC indicator in the format information
EC_INDICATOR = {"L": 1, "M": 0, "Q": 3, "H": 2}
INDICATOR_TO_EC = {v: k for k, v in EC_INDICATOR.items()}

ALPHANUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"


def format_codeword(ec: str, mask: int) -> int:
    return qutil.BCH_type_info((EC_INDICATOR[ec] << 3) | mask)


def valid_format_codewords():
    out = []
    for ec in EC_CHARS:
        for m in range(8):
            out.append((format_codeword(ec, m), ec, m))
    return out


VALID_FORMATS = valid_format_codewords()


def format_positions(N: int):
    """Return list of 15 (r,c) positions for the two format copies.
    copy1 = vertical around TL, copy2 = horizontal split TR/BL."""
    c1, c2 = [], []
    for i in range(15):
        if i < 6:
            r, c = i, 8
        elif i < 8:
            r, c = i + 1, 8
        else:
            r, c = N - 15 + i, 8
        c1.append((r, c))
        if i < 8:
            r, c = 8, N - i - 1
        elif i < 9:
            r, c = 8, 7
        else:
            r, c = 8, 15 - i - 1
        c2.append((r, c))
    return c1, c2


def version_positions(N: int):
    """18 positions for each of the two version info copies (for version >= 7)."""
    c1, c2 = [], []
    for i in range(18):
        c1.append((i // 3, N - 11 + (i % 3)))  # top-right block
        c2.append((N - 11 + (i % 3), i // 3))  # bottom-left block
    return c1, c2


def read_format_info(bits: np.ndarray, N: int, weights=None):
    """bits: NxN bool (True=dark). Returns list of (dist, ec, mask, copy) sorted by dist."""
    c1, c2 = format_positions(N)
    results = []
    for ci, pos in enumerate((c1, c2)):
        v = 0
        for i, (r, c) in enumerate(pos):
            if 0 <= r < N and 0 <= c < N and bits[r, c]:
                v |= 1 << i
        best = None
        for code, ec, m in VALID_FORMATS:
            d = bin(v ^ code).count("1")
            if best is None or d < best[0]:
                best = (d, ec, m)
        results.append((best[0], best[1], best[2], ci))
    # also try combined majority? Keep both copies
    results.sort()
    return results


def version_codeword(version: int) -> int:
    return qutil.BCH_type_number(version)


def read_version_info(bits: np.ndarray, N: int):
    c1, c2 = version_positions(N)
    res = []
    for ci, pos in enumerate((c1, c2)):
        v = 0
        for i, (r, c) in enumerate(pos):
            if 0 <= r < N and 0 <= c < N and bits[r, c]:
                v |= 1 << i
        best = None
        for ver in range(7, 41):
            code = version_codeword(ver)
            d = bin(v ^ code).count("1")
            if best is None or d < best[0]:
                best = (d, ver)
        res.append((best[0], best[1], ci))
    res.sort()
    return res


def mask_bit(mask: int, r: int, c: int) -> bool:
    if mask == 0:
        return (r + c) % 2 == 0
    if mask == 1:
        return r % 2 == 0
    if mask == 2:
        return c % 3 == 0
    if mask == 3:
        return (r + c) % 3 == 0
    if mask == 4:
        return (r // 2 + c // 3) % 2 == 0
    if mask == 5:
        return (r * c) % 2 + (r * c) % 3 == 0
    if mask == 6:
        return ((r * c) % 2 + (r * c) % 3) % 2 == 0
    if mask == 7:
        return ((r + c) % 2 + (r * c) % 3) % 2 == 0
    raise ValueError(mask)


def alignment_positions(version: int):
    return qutil.pattern_position(version)


def function_pattern(version: int, ec: str, mask: int):
    """Return (matrix, fixed) where matrix has bool for fixed modules and None for data.
    fixed is NxN bool True where module value is determined by spec (not data)."""
    N = 17 + 4 * version
    mat = [[None] * N for _ in range(N)]

    def setv(r, c, v):
        if 0 <= r < N and 0 <= c < N:
            mat[r][c] = bool(v)

    # finder patterns + separators
    for r0, c0 in [(0, 0), (0, N - 7), (N - 7, 0)]:
        for r in range(-1, 8):
            for c in range(-1, 8):
                rr, cc = r0 + r, c0 + c
                if 0 <= rr < N and 0 <= cc < N:
                    dark = ((0 <= r <= 6 and c in (0, 6)) or (0 <= c <= 6 and r in (0, 6))
                            or (2 <= r <= 4 and 2 <= c <= 4))
                    setv(rr, cc, dark)
    # timing patterns
    for i in range(8, N - 8):
        setv(6, i, i % 2 == 0)
        setv(i, 6, i % 2 == 0)
    # alignment patterns
    apos = alignment_positions(version)
    for pr in apos:
        for pc in apos:
            if (pr, pc) in ((6, 6), (6, N - 7), (N - 7, 6)):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    dark = abs(dr) == 2 or abs(dc) == 2 or (dr == 0 and dc == 0)
                    setv(pr + dr, pc + dc, dark)
    # dark module
    setv(N - 8, 8, True)
    # format info
    fbits = format_codeword(ec, mask)
    c1, c2 = format_positions(N)
    for i in range(15):
        b = bool((fbits >> i) & 1)
        setv(*c1[i], b)
        setv(*c2[i], b)
    # version info
    if version >= 7:
        vbits = version_codeword(version)
        c1v, c2v = version_positions(N)
        for i in range(18):
            b = bool((vbits >> i) & 1)
            setv(*c1v[i], b)
            setv(*c2v[i], b)
    fixed = np.zeros((N, N), bool)
    vals = np.zeros((N, N), bool)
    for r in range(N):
        for c in range(N):
            if mat[r][c] is not None:
                fixed[r, c] = True
                vals[r, c] = mat[r][c]
    return vals, fixed


def data_positions(version: int, ec: str, mask: int):
    """List of (r,c) data modules in QR bit reading order (MSB first per codeword)."""
    N = 17 + 4 * version
    _, fixed = function_pattern(version, ec, mask)
    pos = []
    row = N - 1
    inc = -1
    for col0 in range(N - 1, 0, -2):
        col = col0 - 1 if col0 <= 6 else col0
        while True:
            for c in (col, col - 1):
                if not fixed[row, c]:
                    pos.append((row, c))
            row += inc
            if row < 0 or row >= N:
                row -= inc
                inc = -inc
                break
    return pos


def blocks_spec(version: int, ec: str):
    blocks = qbase.rs_blocks(version, EC_CONST[ec])
    return [(b.total_count, b.data_count) for b in blocks]


def build_cw_map(version: int, ec: str):
    """interleaved codeword index -> (block_index, local_index)"""
    blocks = blocks_spec(version, ec)
    max_data = max(d for t, d in blocks)
    max_ec = max(t - d for t, d in blocks)
    m = {}
    idx = 0
    for i in range(max_data):
        for bi, (t, d) in enumerate(blocks):
            if i < d:
                m[idx] = (bi, i); idx += 1
    for i in range(max_ec):
        for bi, (t, d) in enumerate(blocks):
            if i < t - d:
                m[idx] = (bi, d + i); idx += 1
    return m, blocks


def matrix_from_data_bytes(data_bytes, version: int, ec: str, mask: int, reedsolo_mod=None):
    """Given the full data codeword bytes (concatenated blocks), build the exact NxN matrix."""
    import reedsolo
    blocks = blocks_spec(version, ec)
    # split data bytes into blocks sequentially
    data_blocks = []
    off = 0
    for t, d in blocks:
        data_blocks.append(list(data_bytes[off:off + d]))
        off += d
    full_blocks = []
    for (t, d), db in zip(blocks, data_blocks):
        nec = t - d
        rsc = reedsolo.RSCodec(nec)
        enc = list(rsc.encode(bytearray(db)))  # data + ec
        full_blocks.append(enc)
    # interleave
    max_data = max(d for t, d in blocks)
    max_ec = max(t - d for t, d in blocks)
    cw = []
    for i in range(max_data):
        for (t, d), fb in zip(blocks, full_blocks):
            if i < d:
                cw.append(fb[i])
    for i in range(max_ec):
        for (t, d), fb in zip(blocks, full_blocks):
            if i < t - d:
                cw.append(fb[d + i])
    vals, fixed = function_pattern(version, ec, mask)
    mat = vals.copy()
    pos = data_positions(version, ec, mask)[:len(cw) * 8]
    assert len(pos) == len(cw) * 8, (len(pos), len(cw))
    for ci, byte in enumerate(cw):
        for j in range(8):
            r, c = pos[ci * 8 + j]
            bit = (byte >> (7 - j)) & 1
            mat[r, c] = bool(bit ^ int(mask_bit(mask, r, c)))
    return mat


def matrix_from_text(text: str, version: int, ec: str, mask: int, optimize: int = 0):
    qr = qrcode.QRCode(version=version, error_correction=EC_CONST[ec], mask_pattern=mask, border=0)
    qr.add_data(text, optimize=optimize)
    qr.make(fit=False)
    mat = np.array([[bool(v) for v in row] for row in qr.modules], dtype=bool)
    return mat
