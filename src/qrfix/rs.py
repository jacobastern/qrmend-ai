"""Fast pure-Python GF(256) Reed-Solomon decoder with errors + erasures for QR blocks.

Conventions follow the QR spec: generator roots alpha^0 .. alpha^(nsym-1), codeword polynomial
coefficients highest-degree first (msg[0] is x^(n-1)).
"""
from __future__ import annotations

# GF(256) tables, primitive polynomial 0x11d
GF_EXP = [0] * 512
GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    GF_EXP[_i] = _x
    GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    GF_EXP[_i] = GF_EXP[_i - 255]


class ReedSolomonError(Exception):
    pass


def gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return GF_EXP[GF_LOG[a] + GF_LOG[b]]


def gf_div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError()
    if a == 0:
        return 0
    return GF_EXP[(GF_LOG[a] - GF_LOG[b]) % 255]


def gf_pow(a: int, power: int) -> int:
    if a == 0:
        return 0 if power > 0 else 1
    return GF_EXP[(GF_LOG[a] * power) % 255]


def gf_inverse(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError()
    return GF_EXP[255 - GF_LOG[a]]


def gf_poly_scale(p, x):
    if x == 0:
        return [0] * len(p)
    lg = GF_LOG[x]
    out = []
    for c in p:
        out.append(0 if c == 0 else GF_EXP[GF_LOG[c] + lg])
    return out


def gf_poly_add(p, q):
    lp, lq = len(p), len(q)
    n = max(lp, lq)
    out = [0] * n
    for i in range(lp):
        out[n - lp + i] = p[i]
    for i in range(lq):
        out[n - lq + i] ^= q[i]
    return out


def gf_poly_mul(p, q):
    lp, lq = len(p), len(q)
    out = [0] * (lp + lq - 1)
    for j in range(lq):
        qj = q[j]
        if qj == 0:
            continue
        lqj = GF_LOG[qj]
        for i in range(lp):
            pi = p[i]
            if pi:
                out[i + j] ^= GF_EXP[GF_LOG[pi] + lqj]
    return out


def gf_poly_eval(p, x):
    if not p:
        return 0
    y = p[0]
    lx = GF_LOG[x] if x else None
    for c in p[1:]:
        if y and lx is not None:
            y = GF_EXP[GF_LOG[y] + lx] ^ c
        else:
            y = (0 if lx is None else y) ^ c if lx is not None else y ^ c if False else (0 ^ c if x == 0 else 0)
    # simple correct version (the branchy fast path above is error-prone for x==0)
    y = p[0]
    for c in p[1:]:
        if x == 0:
            y = c
        else:
            y = (GF_EXP[GF_LOG[y] + lx] if y else 0) ^ c
    return y


def gf_poly_div(dividend, divisor):
    out = list(dividend)
    ld = len(divisor)
    for i in range(len(dividend) - ld + 1):
        coef = out[i]
        if coef != 0:
            lc = GF_LOG[coef]
            for j in range(1, ld):
                dj = divisor[j]
                if dj:
                    out[i + j] ^= GF_EXP[GF_LOG[dj] + lc]
    sep = len(dividend) - ld + 1
    return out[:sep], out[sep:]


def rs_calc_syndromes(msg, nsym):
    # evaluate msg polynomial at alpha^0 .. alpha^(nsym-1) with inlined GF Horner
    exp = GF_EXP; log = GF_LOG
    synd = [0] * nsym
    for i in range(nsym):
        y = msg[0]
        if i == 0:
            for c in msg[1:]:
                y ^= c
        else:
            for c in msg[1:]:
                y = (exp[log[y] + i] if y else 0) ^ c
        synd[i] = y
    return [0] + synd


def rs_find_errata_locator(e_pos):
    e_loc = [1]
    for i in e_pos:
        e_loc = gf_poly_mul(e_loc, gf_poly_add([1], [GF_EXP[i % 255], 0]))
    return e_loc


def rs_find_error_evaluator(synd, err_loc, nsym):
    prod = gf_poly_mul(synd, err_loc)
    _, rem = gf_poly_div(prod, [1] + [0] * (nsym + 1))
    return rem


def rs_forney_syndromes(synd, pos, nmess):
    erase_pos_reversed = [nmess - 1 - p for p in pos]
    fsynd = list(synd[1:])
    for i in range(len(pos)):
        x = GF_EXP[erase_pos_reversed[i] % 255]
        lx = GF_LOG[x]
        for j in range(len(fsynd) - 1):
            a = fsynd[j]
            fsynd[j] = (GF_EXP[GF_LOG[a] + lx] if a else 0) ^ fsynd[j + 1]
    return fsynd


def rs_find_error_locator(synd, nsym, erase_count=0):
    err_loc = [1]
    old_loc = [1]
    synd_shift = max(0, len(synd) - nsym)
    for i in range(nsym - erase_count):
        K = i + synd_shift
        delta = synd[K]
        for j in range(1, len(err_loc)):
            c = err_loc[-(j + 1)]
            s = synd[K - j]
            if c and s:
                delta ^= GF_EXP[GF_LOG[c] + GF_LOG[s]]
        old_loc = old_loc + [0]
        if delta != 0:
            if len(old_loc) > len(err_loc):
                new_loc = gf_poly_scale(old_loc, delta)
                old_loc = gf_poly_scale(err_loc, gf_inverse(delta))
                err_loc = new_loc
            err_loc = gf_poly_add(err_loc, gf_poly_scale(old_loc, delta))
    while len(err_loc) and err_loc[0] == 0:
        del err_loc[0]
    errs = len(err_loc) - 1
    if (errs - erase_count) * 2 + erase_count > nsym:
        raise ReedSolomonError("Too many errors")
    return err_loc


def rs_find_errors(err_loc, nmess):
    errs = len(err_loc) - 1
    err_pos = []
    exp = GF_EXP; log = GF_LOG
    for i in range(nmess):
        ii = i % 255
        y = err_loc[0]
        if ii == 0:
            for c in err_loc[1:]:
                y ^= c
        else:
            for c in err_loc[1:]:
                y = (exp[log[y] + ii] if y else 0) ^ c
        if y == 0:
            err_pos.append(nmess - 1 - i)
    if len(err_pos) != errs:
        raise ReedSolomonError("Could not locate error positions")
    return err_pos


def rs_correct_errata(msg_in, synd, err_pos):
    coef_pos = [len(msg_in) - 1 - p for p in err_pos]
    err_loc = rs_find_errata_locator(coef_pos)
    err_eval = rs_find_error_evaluator(synd[::-1], err_loc, len(err_loc) - 1)[::-1]
    X = [GF_EXP[cp % 255] for cp in coef_pos]
    E = [0] * len(msg_in)
    m = len(X)
    for i in range(m):
        Xi = X[i]
        Xi_inv = gf_inverse(Xi)
        denom = 1
        for j in range(m):
            if j != i:
                denom = gf_mul(denom, 1 ^ gf_mul(Xi_inv, X[j]))
        y = gf_poly_eval(err_eval[::-1], Xi_inv)
        y = gf_mul(Xi, y)
        magnitude = gf_div(y, denom)
        E[err_pos[i]] ^= magnitude
    return gf_poly_add(msg_in, E)


def rs_decode_block(msg_in, nsym, erase_pos=None, only_needed=True):
    """Decode one RS block. Returns corrected list of length len(msg_in) or raises ReedSolomonError."""
    msg = list(msg_in)
    erase_pos = sorted(set(erase_pos or []))
    if len(erase_pos) > nsym:
        raise ReedSolomonError("Too many erasures")
    for p in erase_pos:
        msg[p] = 0
    synd = rs_calc_syndromes(msg, nsym)
    if max(synd) == 0:
        return msg
    fsynd = rs_forney_syndromes(synd, erase_pos, len(msg))
    err_loc = rs_find_error_locator(fsynd, nsym, erase_count=len(erase_pos))
    err_pos = rs_find_errors(err_loc[::-1], len(msg))
    all_pos = list(dict.fromkeys(list(erase_pos) + err_pos))
    corrected = rs_correct_errata(msg, synd, all_pos)
    if max(rs_calc_syndromes(corrected, nsym)) != 0:
        raise ReedSolomonError("Correction failed verification")
    return corrected
