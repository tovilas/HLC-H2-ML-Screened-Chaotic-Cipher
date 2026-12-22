"""Shared helpers for the HLC-H2 experiments. Every number in the paper is produced by the scripts in this
folder from the 12 test images in ../imgs (512 x 512 RGB PNG)."""
import hashlib
import math
import os
import sys

import numpy as np
from PIL import Image
from scipy.stats import norm, chi2 as chi2dist

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import hlc_h2 as H  # noqa: E402

IMG_DIR = os.path.join(ROOT, "imgs")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
NAMES = ["Lenna", "baboon", "barbara", "monarch", "Pepper", "astronaut", "chelsea", "coffee", "rocket", "ihc",
         "retina", "hubble"]
LABEL = {"baboon": "Baboon", "barbara": "Barbara", "Lenna": "Lenna", "monarch": "Monarch", "Pepper": "Peppers",
         "astronaut": "Astronaut", "chelsea": "Chelsea", "coffee": "Coffee", "rocket": "Rocket", "ihc": "IHC",
         "retina": "Retina", "hubble": "Hubble"}
PASSWORD = "correct horse battery staple 2026"          # public test password
MASTER = hashlib.sha256(b"HLC-H2 experiments master key").digest()   # 32 bytes, recorded for reproducibility
SALT = hashlib.sha256(b"HLC-H2 experiments salt").digest()[:16]
_kpw = {}


def kpw(method="scrypt"):
    if method not in _kpw:
        _kpw[method] = H.password_key(PASSWORD, SALT, method)
    return _kpw[method]


def nonce_for(*parts):
    return hashlib.sha256(("HLC-H2 nonce " + " ".join(map(str, parts))).encode()).digest()[:16]


def rng_for(*parts):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(" ".join(map(str, parts)).encode()).digest()[:8], "big"))


def load(name):
    return np.array(Image.open(os.path.join(IMG_DIR, name + ".png")).convert("RGB"))


# ---------------- statistics ----------------
def entropy_bytes(x):
    c = np.bincount(np.asarray(x, dtype=np.uint8).ravel(), minlength=256).astype(np.float64)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum())


def chi2_uniform(x):
    c = np.bincount(np.asarray(x, dtype=np.uint8).ravel(), minlength=256).astype(np.float64)
    e = c.sum() / 256
    return float(((c - e) ** 2 / e).sum())


CHI2_CRIT = float(chi2dist.ppf(0.95, 255))


def corr_all_pairs(ch):
    g = ch.astype(np.float64)
    pairs = [(g[:, :-1], g[:, 1:]), (g[:-1, :], g[1:, :]), (g[:-1, :-1], g[1:, 1:])]
    return [float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) for a, b in pairs]


def corr_image(img):
    m = np.array([corr_all_pairs(img[:, :, c]) for c in range(3)])
    return m.mean(axis=0).tolist(), float(np.abs(m).max())


def mse_psnr(a, b):
    m = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return m, (float("inf") if m == 0 else 10 * math.log10(255 ** 2 / m))


# ---------------- NPCR / UACI (Wu, Noonan and Agaian 2011) ----------------
def wu_critical(N, alpha=0.05, F=255):
    npcr_star = (F - norm.ppf(1 - alpha) * math.sqrt(F / N)) / (F + 1)
    mu = (F + 2) / (3 * F + 3)
    sigma = math.sqrt((F + 2) * (F * F + 2 * F + 3) / (18 * (F + 1) ** 2 * N * F))
    z = norm.ppf(1 - alpha / 2)
    return dict(N=N, npcr_mean=F / (F + 1) * 100, npcr_crit=npcr_star * 100, uaci_mean=mu * 100,
                uaci_lo=(mu - z * sigma) * 100, uaci_hi=(mu + z * sigma) * 100)


CRIT = wu_critical(512 * 512 * 3)      # one test per image pair, over all 786,432 bytes


def npcr_uaci(c1, c2):
    a, b = c1.astype(np.int16), c2.astype(np.int16)
    npcr = float((a != b).mean() * 100)
    uaci = float((np.abs(a - b) / 255.0).mean() * 100)
    return dict(npcr=npcr, uaci=uaci, npcr_pass=bool(npcr >= CRIT["npcr_crit"]),
                uaci_pass=bool(CRIT["uaci_lo"] <= uaci <= CRIT["uaci_hi"]))


def flip(img, rng):
    i, j, c, b = (int(rng.integers(0, img.shape[0])), int(rng.integers(0, img.shape[1])), int(rng.integers(0, 3)),
                  int(rng.integers(0, 8)))
    out = img.copy()
    out[i, j, c] ^= np.uint8(1 << b)
    return out


def aes_gcm(img, key=None, nonce=None):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    key = key or os.urandom(32)
    nonce = nonce or os.urandom(12)
    ct = AESGCM(key).encrypt(nonce, img.tobytes(), None)
    return np.frombuffer(ct[:-16], np.uint8).reshape(img.shape)
