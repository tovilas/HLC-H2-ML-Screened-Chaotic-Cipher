"""
HLC-H2: Henon-Logistic image cipher.

The cipher has five parts (password and key derivation, chaotic keystream, permutation, S-box
diffusion, authentication tag). Every stage has a job that no other stage does, and every stage can be
switched off through the `cfg` dictionary for the ablation study.

Stages (cfg switch in brackets)
-------------------------------
1. Password hardening  [pwd_kdf]   K_pw = scrypt(password, salt)  (RFC 7914).
2. Key derivation      [kdf]       PRK = HMAC(K_pw, master key); one SP 800-108r1 counter-mode
                                   expansion per subkey (param, sbox, perm, mac, chaos||nonce).
                                   Every key bit reaches every subkey.
3. Parameter screen    [screen]    The Henon parameters (a, b) are drawn from the key over a wide range
                                   (a in [1.00, 1.42], b in [0.10, 0.34]) where about 40 % of pairs are
                                   not chaotic. A small regression network (2-16-16-1, integer weights,
                                   exact integer inference) predicts the Lyapunov exponent of a candidate
                                   and rejects unsuitable ones before the exact check.
4. Orbit verification  [verify]    Exact integer check of the candidate from 8 independent starts: each
                                   orbit must stay bounded, must not revisit a state (Brent) and its
                                   Lyapunov exponent, computed with an integer tangent vector, must exceed
                                   0.1 (several starts, because some (a, b) have a second attractor). During encryption
                                   every keystream lane is also checked for escape and repeats; a lane
                                   that fails is restarted from a new derived start.
5. Chaotic keystream   [keystream, nonce, fixed_point]
                                   A lattice of independent Henon orbits, one per lane (image row x
                                   colour channel), in 30-bit fixed-point int64 arithmetic, started from
                                   values derived from the key and a fresh 128-bit nonce. Bits 8..15 of
                                   the state give one keystream byte per lane per step.
6. Logistic S-box      [sbox]      Keyed 8-bit S-box: Fisher-Yates shuffle driven by a fixed-point
                                   Logistic map with key-derived r in [3.99, 4) and start.
7. Keyed permutation   [perm]      Two SHAKE-256 keyed byte permutations, between the diffusion rounds.
                                   They are the only stage that moves data between rows and channels.
8. Diffusion           [chain, rounds, bidir]
                                   Three rounds; in each, a forward and a backward two-tap S-box chain
                                   along every lane:  Y[j] = (S[(X[j] + Y[j-1] + m[j]) mod 256] + Y[j-2]) mod 256.
                                   All lanes are processed together (vectorised over lanes). With the
                                   single-tap rule (chain="single") the bytes where the forward and backward
                                   passes meet stay unchanged too often after a one-bit plaintext change.
9. Authentication      [mac]       HMAC-SHA-256 over version, size, nonce and cipher bytes
                                   (encrypt-then-MAC). Decryption refuses a cipher image whose tag fails.

One key file (master key + salt) serves any number of images; each encryption draws a new nonce, which
is stored with the tag in the cipher PNG.
"""
import hashlib
import hmac
import json
import os

import numpy as np

VERSION = "H2.1"
F = 30                          # fractional bits of the int64 fixed-point Henon lattice
ONE = 1 << F
BOUND = 2 * ONE                 # |x| must stay below 2
BURN = 256                      # discarded steps per lane
A_LO, A_HI = 1.00, 1.42
B_LO, B_HI = 0.10, 0.34
A_LO_F, A_SPAN_F = int(A_LO * ONE), int((A_HI - A_LO) * ONE)
B_LO_F, B_SPAN_F = int(B_LO * ONE), int((B_HI - B_LO) * ONE)
LYAP_MIN = 0.1                  # exact check threshold
VERIFY_BURN, VERIFY_STEPS = 500, 2000
VERIFY_STARTS = 8               # the exact check must pass from 8 independent starts
MAX_CANDIDATES = 64
ROUNDS = 3
SCRYPT_PARAMS = dict(n=2 ** 15, r=8, p=1)
SCREEN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hlc_h2_screen.json")

DEFAULT_CFG = dict(pwd_kdf="scrypt", kdf="sp800108", screen=True, verify=True, keystream="henon",
                   nonce="random", fixed_point=True, sbox="logistic", perm="keyed", chain="two_tap",
                   rounds=ROUNDS, bidir=True, mac=True, float_formula="A")


class AuthenticationError(Exception):
    """The HMAC tag of a cipher image does not verify (wrong password or key file, or a modified image)."""


class WeakParameterError(Exception):
    """No acceptable Henon parameters were found (only possible with the checks switched off)."""


def full_cfg(cfg=None):
    return dict(DEFAULT_CFG, **(cfg or {}))


# =====================================================
# 1-2. PASSWORD HARDENING AND KEY DERIVATION
# =====================================================
def password_key(password, salt, method="scrypt"):
    p = password.encode("utf-8") if isinstance(password, str) else password
    if method == "scrypt":
        return hashlib.scrypt(p, salt=salt, dklen=32, maxmem=64 * 1024 * 1024, **SCRYPT_PARAMS)
    if method == "sha256":                       # ablation: fast, unsalted
        return hashlib.sha256(p).digest()
    raise ValueError(method)


def sp800108(k_in, label, context, length):
    """SP 800-108r1 counter mode, PRF = HMAC-SHA-256:  K(i) = PRF(K_in, [i]_32 || Label || 0x00 || Context || [L]_32)."""
    out, i, L = b"", 1, (8 * length).to_bytes(4, "big")
    while len(out) < length:
        out += hmac.new(k_in, i.to_bytes(4, "big") + label + b"\x00" + context + L, hashlib.sha256).digest()
        i += 1
    return out[:length]


def derive_subkeys(master_key, pwd_key, shape, cfg):
    """Key-level subkeys (no nonce): param, sbox, perm, mac, and the chaos base key."""
    h, w = shape
    ctx = b"HLC-H2" + h.to_bytes(4, "big") + w.to_bytes(4, "big")
    if cfg["kdf"] == "sp800108":
        prk = hmac.new(pwd_key, b"HLC-H2-extract" + master_key, hashlib.sha256).digest()
        return {lab: sp800108(prk, lab.encode(), ctx, 32) for lab in ("param", "sbox", "perm", "mac", "chaos")}
    if cfg["kdf"] == "split":
        # ablation: the common "split the key into parts" design, one 8-byte part per stage
        k = bytes(x ^ y for x, y in zip(master_key, pwd_key))
        part = {"sbox": k[0:8], "perm": k[8:16], "param": k[16:24], "mac": k[24:32]}
        part["chaos"] = part["param"]
        return part
    raise ValueError(cfg["kdf"])


def chaos_key(sub, nonce, cfg):
    if cfg["kdf"] == "sp800108":
        return sp800108(sub["chaos"], b"nonce", nonce, 32)
    return sub["chaos"] + nonce


# =====================================================
# 3. PARAMETER SCREEN: integer regression network
# =====================================================
_screen = None


def load_screen(path=SCREEN_FILE):
    global _screen
    if _screen is None:
        with open(path) as f:
            d = json.load(f)
        _screen = {k: (np.array(v, dtype=np.int64) if isinstance(v, list) else v) for k, v in d.items()}
    return _screen


def screen_predict(u_a, u_b):
    """Predicted Lyapunov exponent * 2^24 for 16-bit inputs u_a, u_b (integers or int arrays).
    Integer weights and shifts only, so the decision is the same on every machine."""
    s = load_screen()
    u = np.stack([np.asarray(u_a, dtype=np.int64), np.asarray(u_b, dtype=np.int64)], axis=-1)   # scale 2^16
    h = np.maximum(u @ s["W1"].T + s["b1"], 0) >> 14          # W1 2^12 -> 2^28 -> 2^14
    h = np.maximum(h @ s["W2"].T + s["b2"], 0) >> 14          # W2 2^12 -> 2^26 -> 2^12
    return (h @ s["W3"].T + s["b3"])[..., 0]                   # W3 2^12 -> 2^24


def screen_accepts(u_a, u_b):
    return screen_predict(u_a, u_b) >= load_screen()["threshold"]


# =====================================================
# 4. EXACT ORBIT VERIFICATION
# =====================================================
def henon_step(x, y, af, bf):
    return y + ONE - ((af * ((x * x) >> F)) >> F), (bf * x) >> F


def verify_orbit(af, bf, x, y, burn=VERIFY_BURN, steps=VERIFY_STEPS):
    """Exact integer check. Returns (ok, reason, lyap_estimate). The Lyapunov exponent is measured with an
    integer tangent vector that is renormalised by shifts, so no floating-point value enters the decision."""
    chk, lam, power = (x, y), 1, 1
    vx, vy, expo = ONE, 0, 0
    for k in range(burn + steps):
        # tangent step v' = J v, J = [[-2 a x, 1], [b, 0]]
        if k >= burn:
            vx, vy = ((-2 * af * x) >> F) * vx // ONE + vy, (bf * vx) >> F
            m = max(abs(vx), abs(vy))
            if m == 0:
                return False, "tangent", -1.0
            sh = m.bit_length() - (F + 1)
            if sh > 0:
                vx >>= sh
                vy >>= sh
                expo += sh
            elif sh < -8:
                vx <<= -sh
                vy <<= -sh
                expo += sh
        x, y = henon_step(x, y, af, bf)
        if not -BOUND < x < BOUND:
            return False, "escape", -1.0
        if (x, y) == chk:
            return False, "cycle", -1.0
        if lam == power:
            chk, lam, power = (x, y), 1, power * 2
        else:
            lam += 1
    m = max(abs(vx), abs(vy))
    log2_growth = expo + (m.bit_length() - (F + 1))
    lyap_x_steps = log2_growth * 693147 // 1000000            # integer: ln 2 ~ 0.693147
    ok = lyap_x_steps * 1000 > int(LYAP_MIN * 1000) * steps
    return ok, ("ok" if ok else "lyapunov"), lyap_x_steps / steps


def _u32(b):
    return int.from_bytes(b, "big")


def verify_multi(af, bf, starts):
    """Exact check from every start in `starts` (list of fixed-point (x, y)); stops at the first failure."""
    for x0, y0 in starts:
        ok, why, _ = verify_orbit(af, bf, x0, y0)
        if not ok:
            return False, why
    return True, "ok"


def verify_starts(k_param, i):
    d = hashlib.shake_256(b"HLC-H2-verify" + k_param + i.to_bytes(4, "big")).digest(8 * VERIFY_STARTS)
    return [((_u32(d[8 * s:8 * s + 4]) * (ONE // 2) >> 32) - ONE // 4,
             (_u32(d[8 * s + 4:8 * s + 8]) * (ONE // 2) >> 32) - ONE // 4) for s in range(VERIFY_STARTS)]


def select_parameters(sub, cfg, report=None):
    """Draw candidates (a, b) from the param subkey; apply the screen and the exact check as configured.
    Returns fixed-point (af, bf). report (dict) receives counts for the experiments."""
    n_screen_rej = n_verify = n_verify_rej = 0
    for i in range(MAX_CANDIDATES):
        d = hmac.new(sub["param"], b"ab" + i.to_bytes(4, "big"), hashlib.sha256).digest()
        ua, ub = _u32(d[0:4]), _u32(d[4:8])
        af = A_LO_F + ((ua * A_SPAN_F) >> 32)
        bf = B_LO_F + ((ub * B_SPAN_F) >> 32)
        if cfg["screen"] and not bool(screen_accepts(ua >> 16, ub >> 16)):
            n_screen_rej += 1
            continue
        if cfg["verify"]:
            n_verify += 1
            ok, why = verify_multi(af, bf, verify_starts(sub["param"], i))
            if not ok:
                n_verify_rej += 1
                continue
        if report is not None:
            report.update(candidate=i, screen_rejected=n_screen_rej, verifications=n_verify,
                          verify_rejected=n_verify_rej, a=af / ONE, b=bf / ONE)
        return af, bf
    raise WeakParameterError("no acceptable parameters")


# =====================================================
# 5. CHAOTIC KEYSTREAM: lattice of Henon orbits
# =====================================================
def _lane_starts(k_chaos, n_lanes, attempt_of_lane):
    """Start values in (-0.25, 0.25), fixed point, from SHAKE-256(k_chaos || lane || attempt)."""
    base = np.frombuffer(hashlib.shake_256(b"HLC-H2-starts" + k_chaos).digest(8 * n_lanes), dtype=">u4")
    base = base.astype(np.int64).reshape(n_lanes, 2)
    for lane in np.nonzero(attempt_of_lane)[0]:
        d = hashlib.shake_256(b"HLC-H2-restart" + k_chaos + int(lane).to_bytes(4, "big")
                              + int(attempt_of_lane[lane]).to_bytes(2, "big")).digest(8)
        base[lane] = [_u32(d[0:4]), _u32(d[4:8])]
    return ((base * (ONE // 2)) >> 32) - ONE // 4


def henon_lattice(af, bf, k_chaos, n_lanes, n_steps, cfg, report=None):
    """Keystream array (n_steps, n_lanes) uint8. Lanes that escape or revisit a state (vectorised Brent
    check) are restarted from a new derived start; decryption repeats the same restarts."""
    attempt = np.zeros(n_lanes, dtype=np.int64)
    restarts = 0
    for _ in range(16):
        st = _lane_starts(k_chaos, n_lanes, attempt)
        if cfg["fixed_point"]:
            ks, bad = _lattice_fixed(af, bf, st[:, 0].copy(), st[:, 1].copy(), n_steps, cfg["verify"])
        else:
            ks, bad = _lattice_float(af / ONE, bf / ONE, st[:, 0] / ONE, st[:, 1] / ONE, n_steps, cfg["float_formula"])
        if not bad.any():
            if report is not None:
                report["lane_restarts"] = restarts
            return ks
        if not cfg["verify"]:
            # no lane check: escaped lanes are clipped, repeating lanes are kept
            if report is not None:
                report["lane_restarts"] = 0
                report["bad_lanes"] = int(bad.sum())
            return ks
        attempt[bad] += 1
        restarts += int(bad.sum())
    raise WeakParameterError("lanes keep failing")


def _lattice_fixed(af, bf, x, y, n_steps, check):
    n = x.size
    out = np.empty((n_steps, n), dtype=np.uint8)
    bad = np.zeros(n, dtype=bool)
    cx, cy = x.copy(), y.copy()
    lam = np.ones(n, dtype=np.int64)
    pw = np.ones(n, dtype=np.int64)
    for k in range(BURN + n_steps):
        x, y = y + ONE - ((af * ((x * x) >> F)) >> F), (bf * x) >> F
        if check:
            esc = (x >= BOUND) | (x <= -BOUND)
            if esc.any():
                bad |= esc
                x = np.where(esc, 0, x)
                y = np.where(esc, 0, y)
            bad |= (x == cx) & (y == cy)
            upd = lam == pw
            cx = np.where(upd, x, cx)
            cy = np.where(upd, y, cy)
            pw = np.where(upd, pw * 2, pw)
            lam = np.where(upd, 1, lam + 1)
        else:
            x = np.clip(x, -BOUND + 1, BOUND - 1)
        if k >= BURN:
            out[k - BURN] = (x >> 8) & 0xFF
    return out, bad


def _lattice_float(a, b, x, y, n_steps, formula):
    """Ablation only: IEEE-754 double precision. Formula "A": (y + 1) - (a*x)*x; formula "B": (1 - a*(x*x)) + y.
    The two are equal in exact arithmetic but round differently."""
    n = x.size
    out = np.empty((n_steps, n), dtype=np.uint8)
    for k in range(BURN + n_steps):
        if formula == "A":
            x, y = y + 1.0 - a * x * x, b * x
        else:
            x, y = (1.0 - a * (x * x)) + y, b * x
        x = np.clip(x, -1.999, 1.999)
        if k >= BURN:
            out[k - BURN] = (np.floor(x * ONE).astype(np.int64) >> 8) & 0xFF
    return out, np.zeros(n, dtype=bool)


def aes_keystream(k_chaos, n_steps, n_lanes):
    """Control only: AES-256-CTR keystream in place of the chaotic lattice."""
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    enc = Cipher(algorithms.AES(hashlib.sha256(k_chaos).digest()), modes.CTR(b"\x00" * 16)).encryptor()
    return np.frombuffer(enc.update(b"\x00" * (n_steps * n_lanes)), dtype=np.uint8).reshape(n_steps, n_lanes)


# =====================================================
# 6. LOGISTIC S-BOX
# =====================================================
def logistic_sbox(k_sbox):
    """Fisher-Yates shuffle with rejection sampling; the bytes come from a 52-bit fixed-point Logistic map
    z <- r z (1 - z), r in [3.99, 4) and z0 in (0.05, 0.95) taken from the key; a state repeat (Brent)
    restarts the map from a new derived start."""
    FR = 52
    one = 1 << FR
    for attempt in range(16):
        d = hashlib.sha256(b"HLC-H2-logistic" + k_sbox + bytes([attempt])).digest()
        r = int(3.99 * one) + (_u32(d[0:4]) * (one // 100) >> 32)
        z = int(0.05 * one) + (_u32(d[4:8]) * int(0.9 * one) >> 32)
        for _ in range(200):
            z = (r * z * (one - z)) >> (2 * FR)
        s = list(range(256))
        chk, lam, power, ok = z, 1, 1, True

        def nxt():
            nonlocal z, chk, lam, power, ok
            z = (r * z * (one - z)) >> (2 * FR)
            if z == chk or z <= 0:
                ok = False
            if lam == power:
                chk, lam, power = z, 1, power * 2
            else:
                lam += 1
            return (z >> 20) & 0xFF

        for i in range(255, 0, -1):
            bound = 256 - (256 % (i + 1))
            while True:
                v = nxt()
                if v < bound or not ok:
                    break
            if not ok:
                break
            j = v % (i + 1)
            s[i], s[j] = s[j], s[i]
        if ok:
            sbox = np.array(s, dtype=np.uint8)
            inv = np.empty(256, dtype=np.uint8)
            inv[sbox] = np.arange(256, dtype=np.uint8)
            return sbox, inv
    raise WeakParameterError("logistic map kept cycling")


# =====================================================
# 7. KEYED PERMUTATIONS
# =====================================================
def keyed_permutation(k_perm, rnd, n):
    keys = np.frombuffer(hashlib.shake_256(b"HLC-H2-perm" + k_perm + bytes([rnd])).digest(8 * n), dtype=">u8")
    return np.argsort(keys, kind="stable")


# =====================================================
# KEY SETUP (cached per key and image size)
# =====================================================
_setup_cache = {}


def key_setup(master_key, pwd_key, shape, cfg, report=None):
    ck = (master_key, pwd_key, shape, json.dumps(cfg, sort_keys=True))
    if ck in _setup_cache and report is None:
        return _setup_cache[ck]
    h, w = shape
    n = h * w * 3
    sub = derive_subkeys(master_key, pwd_key, shape, cfg)
    if cfg["keystream"] == "henon":
        af, bf = select_parameters(sub, cfg, report=report)
    else:
        af = bf = None
    if cfg["sbox"] == "logistic":
        sbox, inv = logistic_sbox(sub["sbox"])
    else:                                         # ablation: identity, the chain becomes linear mod 256
        sbox = inv = np.arange(256, dtype=np.uint8)
    perms = []
    for rnd in range(cfg["rounds"] - 1):
        perms.append(keyed_permutation(sub["perm"], rnd, n) if cfg["perm"] == "keyed" else np.arange(n))
    st = dict(sub=sub, af=af, bf=bf, sbox=sbox, inv=inv, perms=perms,
              iperms=[np.argsort(p) for p in perms])
    if len(_setup_cache) > 64:
        _setup_cache.clear()
    _setup_cache[ck] = st
    return st


def masks_for(st, nonce, shape, cfg, report=None):
    """Keystream masks, shape (passes, w, lanes) with lanes = h * 3."""
    h, w = shape
    lanes = h * 3
    passes = cfg["rounds"] * (2 if cfg["bidir"] else 1)
    if cfg["keystream"] == "zero":
        return np.zeros((passes, w, lanes), dtype=np.uint8)
    kc = chaos_key(st["sub"], nonce, cfg)
    if cfg["keystream"] == "aes":
        ks = aes_keystream(kc, passes * w, lanes)
    else:
        ks = henon_lattice(st["af"], st["bf"], kc, lanes, passes * w, cfg, report=report)
    return ks.reshape(passes, w, lanes)


# =====================================================
# 8. DIFFUSION
# =====================================================
def _to_lanes(flat, h, w):
    """Byte vector in image order (h, w, 3) -> array (w, h*3): one lane per row and channel."""
    return np.ascontiguousarray(flat.reshape(h, w, 3).transpose(1, 0, 2).reshape(w, h * 3))


def _from_lanes(arr, h, w):
    return np.ascontiguousarray(arr.reshape(w, h, 3).transpose(1, 0, 2)).reshape(-1)


def _chain_fwd(x, m, sbox, mode):
    """x, m: (w, lanes) uint8. Sequential along w, vectorised over lanes."""
    w, L = x.shape
    y = np.empty_like(x)
    p1 = np.zeros(L, dtype=np.int64)
    p2 = np.zeros(L, dtype=np.int64)
    s = sbox.astype(np.int64)
    xi, mi = x.astype(np.int64), m.astype(np.int64)
    for j in range(w):
        if mode == "two_tap":
            v = (s[(xi[j] + p1 + mi[j]) & 0xFF] + p2) & 0xFF
        elif mode == "single":
            v = s[(xi[j] + p1 + mi[j]) & 0xFF]
        else:                                     # "xor": linear XOR chaining (ablation)
            v = xi[j] ^ p1 ^ mi[j]
        y[j] = v
        p2, p1 = p1, v
    return y


def _chain_inv(y, m, inv, mode):
    yi, mi = y.astype(np.int64), m.astype(np.int64)
    w, L = y.shape
    z = np.zeros((1, L), dtype=np.int64)
    prev1 = np.vstack([z, yi[:-1]])
    if mode == "two_tap":
        prev2 = np.vstack([z, z, yi[:-2]])[:w]
        return ((inv.astype(np.int64)[(yi - prev2) & 0xFF] - prev1 - mi) & 0xFF).astype(np.uint8)
    if mode == "single":
        return ((inv.astype(np.int64)[yi] - prev1 - mi) & 0xFF).astype(np.uint8)
    return (yi ^ prev1 ^ mi).astype(np.uint8)


def diffuse(img, st, masks, cfg):
    h, w, _ = img.shape
    data = img.reshape(-1).copy()
    k = 0
    for rnd in range(cfg["rounds"]):
        x = _to_lanes(data, h, w)
        x = _chain_fwd(x, masks[k], st["sbox"], cfg["chain"])
        k += 1
        if cfg["bidir"]:
            x = _chain_fwd(x[::-1].copy(), masks[k], st["sbox"], cfg["chain"])[::-1]
            k += 1
        data = _from_lanes(x, h, w)
        if rnd < cfg["rounds"] - 1:
            data = data[st["perms"][rnd]]
    return data.reshape(h, w, 3)


def undiffuse(enc, st, masks, cfg):
    h, w, _ = enc.shape
    data = enc.reshape(-1).copy()
    per = 2 if cfg["bidir"] else 1
    for rnd in range(cfg["rounds"] - 1, -1, -1):
        if rnd < cfg["rounds"] - 1:
            data = data[st["iperms"][rnd]]
        x = _to_lanes(data, h, w)
        k = rnd * per
        if cfg["bidir"]:
            x = _chain_inv(x[::-1].copy(), masks[k + 1], st["inv"], cfg["chain"])[::-1]
        x = _chain_inv(np.ascontiguousarray(x), masks[k], st["inv"], cfg["chain"])
        data = _from_lanes(x, h, w)
    return data.reshape(h, w, 3)


# =====================================================
# 9. AUTHENTICATION AND TOP-LEVEL FUNCTIONS
# =====================================================
def mac_tag(st, nonce, enc):
    h, w, _ = enc.shape
    header = b"HLC-H2" + VERSION.encode() + h.to_bytes(4, "big") + w.to_bytes(4, "big") + nonce
    return hmac.new(st["sub"]["mac"], header + enc.tobytes(), hashlib.sha256).hexdigest()


def new_nonce(cfg):
    return b"\x00" * 16 if cfg["nonce"] == "fixed" else os.urandom(16)


def encrypt(img, master_key, pwd_key, cfg=None, nonce=None, report=None):
    """img: (h, w, 3) uint8. Returns (cipher image, nonce, tag or None)."""
    cfg = full_cfg(cfg)
    img = np.ascontiguousarray(img, dtype=np.uint8)
    h, w, _ = img.shape
    nonce = new_nonce(cfg) if nonce is None else nonce
    st = key_setup(master_key, pwd_key, (h, w), cfg, report=report)
    masks = masks_for(st, nonce, (h, w), cfg, report=report)
    enc = diffuse(img, st, masks, cfg)
    tag = mac_tag(st, nonce, enc) if cfg["mac"] else None
    return enc, nonce, tag


def decrypt(enc, master_key, pwd_key, nonce, tag=None, cfg=None):
    cfg = full_cfg(cfg)
    enc = np.ascontiguousarray(enc, dtype=np.uint8)
    h, w, _ = enc.shape
    st = key_setup(master_key, pwd_key, (h, w), cfg)
    if cfg["mac"]:
        if tag is None or not hmac.compare_digest(mac_tag(st, nonce, enc), tag):
            raise AuthenticationError("tag does not verify: wrong password or key file, or modified cipher image")
    masks = masks_for(st, nonce, (h, w), cfg)
    return undiffuse(enc, st, masks, cfg)


# ---------------- key files and PNG files ----------------
def new_key(password, cfg=None):
    """Returns (key dict for the key file, K_pw)."""
    cfg = full_cfg(cfg)
    key = dict(master_key=os.urandom(32), salt=os.urandom(16))
    return key, password_key(password, key["salt"], cfg["pwd_kdf"])


def save_key(path, key, cfg=None):
    with open(path, "w") as f:
        json.dump(dict(version=VERSION, master_key=key["master_key"].hex(), salt=key["salt"].hex(),
                       cfg=full_cfg(cfg)), f, indent=1)


def load_key(path):
    with open(path) as f:
        d = json.load(f)
    return dict(master_key=bytes.fromhex(d["master_key"]), salt=bytes.fromhex(d["salt"])), full_cfg(d.get("cfg"))


def save_cipher_png(path, enc, nonce, tag):
    from PIL import Image, PngImagePlugin
    info = PngImagePlugin.PngInfo()
    info.add_text("hlc_version", VERSION)
    info.add_text("hlc_nonce", nonce.hex())
    if tag:
        info.add_text("hlc_tag", tag)
    Image.fromarray(enc).save(path, pnginfo=info)


def read_cipher_png(path):
    from PIL import Image
    im = Image.open(path)
    im.load()
    t = getattr(im, "text", {}) or {}
    return np.array(im.convert("RGB")), bytes.fromhex(t["hlc_nonce"]), t.get("hlc_tag")


def encrypt_file(path, out_path, key, pwd_key, cfg=None):
    from PIL import Image
    img = np.array(Image.open(path).convert("RGB"))
    enc, nonce, tag = encrypt(img, key["master_key"], pwd_key, cfg)
    save_cipher_png(out_path, enc, nonce, tag)
    return out_path


def decrypt_file(path, out_path, key, pwd_key, cfg=None):
    from PIL import Image
    enc, nonce, tag = read_cipher_png(path)
    dec = decrypt(enc, key["master_key"], pwd_key, nonce, tag, cfg)
    Image.fromarray(dec).save(out_path)
    return out_path
