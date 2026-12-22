"""Ablation study of HLC-H2 on the 12 test images: each stage is switched off (or replaced) in turn and the
same tests are run. Writes results/ablation.json.
Generic tests (every variant, every image):
  lossless   encryption followed by decryption returns the image
  stats      entropy, chi-square (all three channels below the 5 % critical value), largest |r|
  strict     NPCR/UACI for 5 one-bit plaintext changes under the same key and nonce (Wu et al. criteria)
  repeat     the same image encrypted twice with different nonces: NPCR/UACI, identical or not
  linear     additive-difference consistency: for images P1, P2 and the same +1 change at one byte, the share of
             cipher bytes where C(P1') - C(P1) = C(P2') - C(P2) (mod 256); 1/256 = 0.39 % for an ideal cipher
Stage-specific tests:
  keybit     32 single-bit changes of the master key (bits 0, 8, ..., 248) per image: cipher unchanged or not
  meet       bytes in the last 5 columns (where the forward and backward passes of the last round meet) that stay
             unchanged after a one-bit plaintext change under the same key and nonce; 20 changes per image;
             compared with 1/256 by an exact binomial test (full cipher and single-tap chain)
  tamper     one-bit change of the cipher image, wrong password: rejected or not
  guess      time per password guess
  cross      keystream and decryption with a second, equivalent implementation (float: other rounding order;
             fixed point: pure-Python integers)"""
import json, os, statistics, sys, time
from multiprocessing import Pool
import numpy as np
from common2 import (H, CHI2_CRIT, MASTER, NAMES, PASSWORD, RES, SALT, chi2_uniform, corr_image, entropy_bytes,
                     flip, kpw, load, nonce_for, npcr_uaci, rng_for)

VARIANTS = {
    "full": {},
    "pwd_sha256": {"pwd_kdf": "sha256"},
    "kdf_split": {"kdf": "split"},
    "no_screen": {"screen": False},
    "no_verify": {"verify": False},
    "no_screen_verify": {"screen": False, "verify": False},
    "float": {"fixed_point": False},
    "zero_keystream": {"keystream": "zero"},
    "fixed_nonce": {"nonce": "fixed"},
    "aes_keystream": {"keystream": "aes"},
    "sbox_identity": {"sbox": "identity"},
    "no_perm": {"perm": "identity"},
    "xor_chain": {"chain": "xor"},
    "single_tap": {"chain": "single"},
    "fwd_only": {"bidir": False},
    "rounds1": {"rounds": 1},
    "rounds2": {"rounds": 2},
    "no_mac": {"mac": False},
}
FLIPS = 5


def nonce_of(cfg, *parts):
    return b"\x00" * 16 if cfg.get("nonce") == "fixed" else nonce_for(*parts)


def one(args):
    vname, name = args
    cfg = H.full_cfg(VARIANTS[vname])
    K = kpw(cfg["pwd_kdf"])
    img = load(name)
    n0 = nonce_of(cfg, "abl", name, 0)
    enc, _, tag = H.encrypt(img, MASTER, K, cfg, nonce=n0)
    dec = H.decrypt(enc, MASTER, K, n0, tag, cfg)
    corr, maxr = corr_image(enc)
    out = dict(variant=vname, image=name, lossless=bool(np.array_equal(dec, img)),
               entropy_min=min(entropy_bytes(enc[:, :, c]) for c in range(3)),
               chi2_max=max(chi2_uniform(enc[:, :, c]) for c in range(3)), max_abs_corr=maxr)
    rng = rng_for("abl", name)
    out["strict"] = [npcr_uaci(enc, H.encrypt(flip(img, rng), MASTER, K, cfg, nonce=n0)[0]) for _ in range(FLIPS)]
    e_rep = H.encrypt(img, MASTER, K, cfg, nonce=nonce_of(cfg, "abl", name, 1))[0]
    out["repeat"] = dict(npcr_uaci(enc, e_rep), identical=bool(np.array_equal(enc, e_rep)))
    other = load(NAMES[(NAMES.index(name) + 1) % len(NAMES)])
    i, j, c = int(rng.integers(0, 512)), int(rng.integers(0, 512)), int(rng.integers(0, 3))
    d = []
    for P in (img, other):
        P2 = P.copy()
        P2[i, j, c] = (int(P2[i, j, c]) + 1) % 256
        e1 = H.encrypt(P, MASTER, K, cfg, nonce=n0)[0].astype(np.int16)
        e2 = H.encrypt(P2, MASTER, K, cfg, nonce=n0)[0].astype(np.int16)
        d.append((e2 - e1) % 256)
    out["linear"] = float((d[0] == d[1]).mean() * 100)
    return out


def keybit_one(args):
    vname, name = args
    cfg = H.full_cfg(VARIANTS[vname])
    K = kpw()
    img = load(name)
    n0 = nonce_for("kb", name)
    enc, _, tag = H.encrypt(img, MASTER, K, cfg, nonce=n0)
    res = []
    for bit in range(0, 256, 8):
        mk = bytearray(MASTER)
        mk[bit // 8] ^= 1 << (bit % 8)
        e2, _, t2 = H.encrypt(img, bytes(mk), K, cfg, nonce=n0)
        r = npcr_uaci(enc, e2)
        res.append(dict(bit=bit, identical=bool(np.array_equal(enc, e2)), npcr=r["npcr"], npcr_pass=r["npcr_pass"],
                        uaci_pass=r["uaci_pass"], tag_changed=(t2 != tag)))
    return dict(variant=vname, image=name, bits=res)


def meet_one(args):
    vname, name = args
    cfg = H.full_cfg(VARIANTS[vname])
    K = kpw()
    img = load(name)
    n0 = nonce_for("meet", name)
    enc = H.encrypt(img, MASTER, K, cfg, nonce=n0)[0]
    rng = rng_for("meet", name)
    eq_end = eq_all = n_end = n_all = npass = 0
    for _ in range(20):
        e2 = H.encrypt(flip(img, rng), MASTER, K, cfg, nonce=n0)[0]
        eq = enc == e2
        eq_end += int(eq[:, -5:].sum()); n_end += eq[:, -5:].size
        eq_all += int(eq.sum()); n_all += eq.size
        npass += npcr_uaci(enc, e2)["npcr_pass"]
    return dict(variant=vname, image=name, eq_end=eq_end, n_end=n_end, eq_all=eq_all, n_all=n_all, npcr_pass=npass, pairs=20)


def tamper_one(args):
    vname, name = args
    cfg = H.full_cfg(VARIANTS[vname])
    K = kpw()
    img = load(name)
    n0 = nonce_for("tamper", name)
    enc, _, tag = H.encrypt(img, MASTER, K, cfg, nonce=n0)
    e2 = flip(enc, rng_for("tamper", name))
    out = dict(variant=vname, image=name)
    for lab, args2 in (("tampered", (e2, MASTER, K)), ("wrong_password", (enc, MASTER, H.password_key(PASSWORD + "x", SALT)))):
        try:
            dec = H.decrypt(args2[0], args2[1], args2[2], n0, tag, cfg)
            out[lab] = dict(rejected=False, plaintext_correct=bool(np.array_equal(dec, img)),
                            wrong_pct=float((dec != img).mean() * 100))
        except H.AuthenticationError:
            out[lab] = dict(rejected=True)
    return out


def guess(method, reps):
    ts = []
    for k in range(reps):
        t = time.perf_counter()
        H.password_key(PASSWORD + str(k), SALT, method)
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def cross():
    """Second implementations. float: formula B for decryption. fixed point: pure-Python integer lattice."""
    out = dict(float=[], fixed=[])
    for name in NAMES:
        img = load(name)
        n0 = nonce_for("cross", name)
        cA = H.full_cfg(dict(fixed_point=False, float_formula="A"))
        cB = H.full_cfg(dict(fixed_point=False, float_formula="B"))
        enc, _, tag = H.encrypt(img, MASTER, kpw(), cA, nonce=n0)
        dec = H.decrypt(enc, MASTER, kpw(), n0, tag, cB)
        stA = H.key_setup(MASTER, kpw(), (512, 512), cA)
        ksA = H.masks_for(stA, n0, (512, 512), cA)
        ksB = H.masks_for(H.key_setup(MASTER, kpw(), (512, 512), cB), n0, (512, 512), cB)
        out["float"].append(dict(image=name, lossless=bool(np.array_equal(dec, img)),
                                 keystream_bytes_differ_pct=float((ksA != ksB).mean() * 100),
                                 tag_accepted=True, wrong_pct=float((dec != img).mean() * 100)))
    # fixed point: numpy int64 lattice vs scalar Python integers for 4 lanes
    cfg = H.full_cfg()
    st = H.key_setup(MASTER, kpw(), (512, 512), cfg)
    for name in NAMES:
        n0 = nonce_for("cross", name)
        ks = H.masks_for(st, n0, (512, 512), cfg).reshape(-1, 1536)
        kc = H.chaos_key(st["sub"], n0, cfg)
        starts = H._lane_starts(kc, 1536, np.zeros(1536, dtype=np.int64))
        same = True
        for lane in (0, 1, 767, 1535):
            x, y = int(starts[lane, 0]), int(starts[lane, 1])
            seq = []
            for k in range(H.BURN + ks.shape[0]):
                x, y = H.henon_step(x, y, st["af"], st["bf"])
                if k >= H.BURN:
                    seq.append((x >> 8) & 0xFF)
            same &= bool(np.array_equal(np.array(seq, dtype=np.uint8), ks[:, lane]))
        out["fixed"].append(dict(image=name, python_int_equals_numpy=same))
    return out


if __name__ == "__main__":
    t0 = time.time()
    kpw(); kpw("sha256")
    jobs = [(v, n) for v in VARIANTS for n in NAMES]
    with Pool(4) as p:
        gen = p.map(one, jobs, chunksize=2)
        kb = p.map(keybit_one, [(v, n) for v in ("full", "kdf_split") for n in NAMES], chunksize=1)
        mt = p.map(meet_one, [(v, n) for v in ("full", "single_tap") for n in NAMES], chunksize=1)
        tp = p.map(tamper_one, [(v, n) for v in ("full", "no_mac") for n in NAMES], chunksize=1)
    res = dict(variants=VARIANTS, generic=gen, keybit=kb, meet=mt, tamper=tp,
               guess=dict(scrypt=guess("scrypt", 20), sha256=guess("sha256", 2000)), cross=cross())
    json.dump(res, open(os.path.join(RES, "ablation.json"), "w"), indent=1, default=lambda o: o.item())
    print("done %.0f s" % (time.time() - t0))
