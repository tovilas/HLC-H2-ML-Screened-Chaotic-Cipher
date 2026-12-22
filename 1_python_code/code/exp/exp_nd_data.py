"""Data for the neural distinguishers. For every scheme and each of the 12 images, K = 6 independent keys
(different master keys). Under each key: c1 = cipher image of the plain image P (nonce n_k), and c2 = F = 2
cipher images of P with one bit flipped, encrypted with the SAME key and nonce (the strict setting).
Schemes: hlc_h2 and its ablation variants (single_tap, fwd_only, rounds2, no_perm, sbox_identity, xor_chain);
aes_ctr (fresh key and nonce for every encryption) and aes_ctr_reused (key and nonce reused for c2: positive
control). Keystreams: 100 keys per generator (hlc_h2 lattice, first 524,288 bytes step by step over the lanes;
AES-256-CTR; os.urandom). Writes ../nd_data/*.npz (large; not part of the results folder)."""
import hashlib, os, sys
from multiprocessing import Pool
import numpy as np
from common2 import H, NAMES, ROOT, kpw, load, nonce_for

OUT = os.environ.get("ND_DATA", os.path.join(ROOT, "..", "nd_data"))
K, F, NK, NKS = 6, 2, 100, 524288
VARIANTS = {"hlc_h2": {}, "single_tap": {"chain": "single"}, "fwd_only": {"bidir": False}, "rounds2": {"rounds": 2},
            "no_perm": {"perm": "identity"}, "sbox_identity": {"sbox": "identity"}, "xor_chain": {"chain": "xor"}}
SCHEMES = list(VARIANTS) + ["aes_ctr", "aes_ctr_reused"]


def aes_stream(key, nonce, n):
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    return np.frombuffer(Cipher(algorithms.AES(key), modes.CTR(nonce)).encryptor().update(bytes(n)), np.uint8)


def flips(img, rng):
    out = []
    for _ in range(F):
        i, j, c, b = (int(rng.integers(0, 512)), int(rng.integers(0, 512)), int(rng.integers(0, 3)), int(rng.integers(0, 8)))
        p = img.copy(); p[i, j, c] ^= np.uint8(1 << b); out.append(p)
    return out


def run(args):
    scheme, name, k = args
    img = load(name)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"nd flips {name} {k}".encode()).digest()[:8], "big"))
    p2s = flips(img, rng)
    if scheme.startswith("aes_ctr"):
        r = np.random.default_rng(int.from_bytes(hashlib.sha256(f"nd aes {name} {k}".encode()).digest()[:8], "big"))
        key, nonce = r.bytes(32), r.bytes(16)
        c1 = img ^ aes_stream(key, nonce, img.size).reshape(img.shape)
        c2 = []
        for p in p2s:
            if scheme == "aes_ctr":
                key, nonce = r.bytes(32), r.bytes(16)
            c2.append(p ^ aes_stream(key, nonce, img.size).reshape(img.shape))
        return name, k, c1, np.stack(c2)
    cfg = VARIANTS[scheme]
    mk = hashlib.sha256(b"ND master key %d" % k).digest()
    n = nonce_for("nd", name, k)
    c1 = H.encrypt(img, mk, kpw(), cfg, nonce=n)[0]
    c2 = np.stack([H.encrypt(p, mk, kpw(), cfg, nonce=n)[0] for p in p2s])
    return name, k, c1, c2


def keystream(args):
    gen, k = args
    if gen == "urandom":
        return k, np.frombuffer(os.urandom(NKS), np.uint8)
    if gen == "aes_ctr":
        return k, aes_stream(os.urandom(32), os.urandom(16), NKS)
    mk = hashlib.sha256(b"ND keystream key %d" % k).digest()
    cfg = H.full_cfg()
    st = H.key_setup(mk, kpw(), (512, 512), cfg)
    return k, H.masks_for(st, nonce_for("ndks", k), (512, 512), cfg).reshape(-1)[:NKS].copy()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    kpw()
    with Pool(4) as pool:
        for scheme in SCHEMES:
            res = pool.map(run, [(scheme, n, k) for n in NAMES for k in range(K)], chunksize=1)
            np.savez(os.path.join(OUT, f"{scheme}.npz"), names=np.array([r[0] for r in res]),
                     keys=np.array([r[1] for r in res]), c1=np.stack([r[2] for r in res]), c2=np.stack([r[3] for r in res]))
            print(scheme, "done", flush=True)
        for gen in ("hlc_h2", "aes_ctr", "urandom"):
            res = sorted(pool.map(keystream, [(gen, k) for k in range(NK)]), key=lambda t: t[0])
            np.savez(os.path.join(OUT, f"ks_{gen}.npz"), ks=np.stack([r[1] for r in res]))
            print("ks", gen, "done", flush=True)
