"""Security analysis of HLC-H2 on the 12 test images, with AES-256-GCM as reference. Writes results/main.json.
One key file (experiment master key + salt, test password) serves all images, as in normal use; every
encryption gets its own nonce (derived from the image name and trial number, for reproducibility).
  stats    per image: lossless decryption, entropy, local entropy, chi-square, adjacent-pixel correlation,
           NPCR/UACI for one-bit plaintext changes (a) under the same key AND nonce (the strict setting),
           (b) in normal use (new nonce), (c) the same image encrypted twice (new nonce)
  keysens  one-bit change of master key, salt, nonce; one-character change of the password
  special  all-black and all-white images
  robust   salt-and-pepper noise and occlusion of the cipher image (with and without the tag check)
  timing   key setup, encryption, decryption (median of 10), AES-256-GCM"""
import json, os, statistics, sys, time
from multiprocessing import Pool
import numpy as np
from common2 import (H, CHI2_CRIT, CRIT, MASTER, NAMES, PASSWORD, RES, SALT, aes_gcm, chi2_uniform, corr_image,
                     entropy_bytes, flip, kpw, load, mse_psnr, nonce_for, npcr_uaci, rng_for)

TRIALS = 10
KB, NB = 44, 30


def local_entropy(ch, rng):
    g = 512 // KB
    cells = rng.choice(g * g, NB, replace=False)
    return float(np.mean([entropy_bytes(ch[(c // g) * KB:(c // g + 1) * KB, (c % g) * KB:(c % g + 1) * KB]) for c in cells]))


def localcrit(trials=20000):
    rng = np.random.default_rng(2026)
    vals = np.array([np.mean([entropy_bytes(b) for b in rng.integers(0, 256, (NB, KB * KB), dtype=np.uint8)])
                     for _ in range(trials)])
    return dict(trials=trials, lo=float(np.quantile(vals, 0.025)), hi=float(np.quantile(vals, 0.975)), mean=float(vals.mean()))


def describe(enc, img, lrng):
    corr_c, maxr = corr_image(enc)
    return dict(entropy=[entropy_bytes(enc[:, :, c]) for c in range(3)],
                local_entropy=[local_entropy(enc[:, :, c], lrng) for c in range(3)],
                chi2=[chi2_uniform(enc[:, :, c]) for c in range(3)], corr=corr_c, max_abs_corr=maxr,
                corr_plain=corr_image(img)[0], entropy_plain=[entropy_bytes(img[:, :, c]) for c in range(3)])


def stats_one(args):
    name, scheme = args
    img = load(name)
    rng = rng_for("main", name)
    out = dict(image=name, scheme=scheme)
    if scheme == "aes_gcm":
        enc = aes_gcm(img)
        out["lossless"] = True
        out["normal"] = [npcr_uaci(enc, aes_gcm(flip(img, rng))) for _ in range(TRIALS)]
        out["repeat"] = [npcr_uaci(enc, aes_gcm(img)) for _ in range(TRIALS)]
    else:
        K = kpw()
        n0 = nonce_for(name, 0)
        enc, _, tag = H.encrypt(img, MASTER, K, nonce=n0)
        out["lossless"] = bool(np.array_equal(H.decrypt(enc, MASTER, K, n0, tag), img))
        out["strict"], out["normal"], out["repeat"] = [], [], []
        for t in range(TRIALS):
            p2 = flip(img, rng)
            out["strict"].append(npcr_uaci(enc, H.encrypt(p2, MASTER, K, nonce=n0)[0]))
            out["normal"].append(npcr_uaci(enc, H.encrypt(p2, MASTER, K, nonce=nonce_for(name, "n", t))[0]))
            out["repeat"].append(npcr_uaci(enc, H.encrypt(img, MASTER, K, nonce=nonce_for(name, "r", t))[0]))
        if name in ("Pepper", "Lenna"):
            np.save(os.path.join(RES, f"main_{name}_enc.npy"), enc)
    out.update(describe(enc, img, np.random.default_rng(11)))
    return out


def keysens_one(name):
    img = load(name)
    K = kpw()
    n0 = nonce_for(name, 0)
    enc, _, tag = H.encrypt(img, MASTER, K, nonce=n0)
    salt2 = bytes([SALT[0] ^ 1]) + SALT[1:]
    mods = {"master key (1 bit)": (bytes([MASTER[0] ^ 1]) + MASTER[1:], K, n0),
            "salt (1 bit)": (MASTER, H.password_key(PASSWORD, salt2), n0),
            "password (1 character)": (MASTER, H.password_key(PASSWORD[:-1] + "7", SALT), n0),
            "nonce (1 bit)": (MASTER, K, bytes([n0[0] ^ 1]) + n0[1:])}
    out = []
    for comp, (mk2, k2, nn) in mods.items():
        e2 = H.encrypt(img, mk2, k2, nonce=nn)[0]
        r = npcr_uaci(enc, e2)
        try:
            H.decrypt(enc, mk2, k2, nn, tag)
            rejected = False
        except H.AuthenticationError:
            rejected = True
        dw = H.decrypt(enc, mk2, k2, nn, cfg=dict(mac=False))
        out.append(dict(image=name, component=comp, npcr=r["npcr"], uaci=r["uaci"], npcr_pass=r["npcr_pass"],
                        uaci_pass=r["uaci_pass"], tag_rejected=rejected,
                        wrong_dec_npcr=float((dw != img).mean() * 100), wrong_dec_psnr=mse_psnr(img, dw)[1]))
    return out


def special():
    res = {}
    for lab, val in (("black", 0), ("white", 255)):
        img = np.full((512, 512, 3), val, np.uint8)
        enc = H.encrypt(img, MASTER, kpw(), nonce=nonce_for(lab))[0]
        corr, maxr = corr_image(enc)
        res[lab] = dict(entropy=[entropy_bytes(enc[:, :, c]) for c in range(3)],
                        chi2=[chi2_uniform(enc[:, :, c]) for c in range(3)], corr=corr, max_abs_corr=maxr)
        np.save(os.path.join(RES, f"main_{lab}_enc.npy"), enc)
    return res


def robust_one(name):
    img = load(name)
    K = kpw()
    n0 = nonce_for(name, 0)
    enc, _, tag = H.encrypt(img, MASTER, K, nonce=n0)
    rng = rng_for("robust", name)
    attacks = {}
    for d in (0.001, 0.01):
        e = enc.copy().reshape(-1)
        m = rng.random(e.size) < d
        e[m] = rng.choice([0, 255], m.sum())
        attacks[f"salt-and-pepper {d:.1%}"] = e.reshape(enc.shape)
    for frac, lab in ((1 / 16, "occlusion 1/16"), (1 / 4, "occlusion 1/4")):
        e = enc.copy()
        s = int(512 * np.sqrt(frac))
        e[:s, :s] = 0
        attacks[lab] = e
    out = []
    for lab, e in attacks.items():
        try:
            H.decrypt(e, MASTER, K, n0, tag)
            accepted = True
        except H.AuthenticationError:
            accepted = False
        dec = H.decrypt(e, MASTER, K, n0, cfg=dict(mac=False))
        out.append(dict(image=name, attack=lab, accepted=accepted, psnr_no_tag=mse_psnr(img, dec)[1],
                        pixels_wrong_pct=float((dec != img).any(axis=2).mean() * 100)))
        if name == "Pepper" and lab == "occlusion 1/16":
            np.save(os.path.join(RES, "main_pepper_occl_dec.npy"), dec)
    return out


def med(f, R=10):
    ts = []
    for _ in range(R):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def timing(name="baboon"):
    img = load(name)
    K = kpw()
    n0 = nonce_for(name, 0)

    def setup():
        H._setup_cache.clear()
        H.key_setup(MASTER, H.password_key(PASSWORD, SALT), (512, 512), H.full_cfg())
    out = dict(image=name, password_kdf=med(lambda: H.password_key(PASSWORD, SALT)), key_setup_total=med(setup, 5))
    H.encrypt(img, MASTER, K, nonce=n0)
    enc, _, tag = H.encrypt(img, MASTER, K, nonce=n0)
    out["encrypt"] = med(lambda: H.encrypt(img, MASTER, K, nonce=n0))
    out["decrypt"] = med(lambda: H.decrypt(enc, MASTER, K, n0, tag))
    st = H.key_setup(MASTER, K, (512, 512), H.full_cfg())
    out["keystream_only"] = med(lambda: H.masks_for(st, n0, (512, 512), H.full_cfg()))
    key = os.urandom(32)
    out["aes_gcm_encrypt"] = med(lambda: aes_gcm(img, key), 50)
    return out


if __name__ == "__main__":
    t0 = time.time()
    kpw()
    with Pool(4) as p:
        stats = p.map(stats_one, [(n, "hlc_h2") for n in NAMES] + [(n, "aes_gcm") for n in NAMES], chunksize=1)
        ks = sum(p.map(keysens_one, NAMES, chunksize=1), [])
        rb = sum(p.map(robust_one, NAMES, chunksize=1), [])
    res = dict(crit=CRIT, chi2_crit=CHI2_CRIT, stats=stats, keysens=ks, robust=rb, special=special(),
               localcrit=localcrit())
    res["timing"] = timing()
    json.dump(res, open(os.path.join(RES, "main.json"), "w"), indent=1, default=lambda o: o.item())
    print("done %.0f s" % (time.time() - t0))
