"""Automatic tests for HLC-H2. Run:  python3 -m pytest test_hlc_h2.py   (or  python3 test_hlc_h2.py).
They check: exact round trip for every switch setting; rejection of wrong passwords, wrong key files, wrong
nonces and modified cipher images; that two encryptions of one image differ; that the integer screen and the
fixed-point lattice give the recorded reference values (so results are the same on every machine); and that
the paper's key settings reproduce the recorded cipher-image hash."""
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlc_h2 as H  # noqa: E402

PW = "correct horse battery staple 2026"
MK = hashlib.sha256(b"HLC-H2 experiments master key").digest()
SALT = hashlib.sha256(b"HLC-H2 experiments salt").digest()[:16]
NONCE = hashlib.sha256(b"HLC-H2 unit test nonce").digest()[:16]
_K = None


def kpw():
    global _K
    if _K is None:
        _K = H.password_key(PW, SALT)
    return _K


def image(h=64, w=48, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_round_trip_all_switches():
    img = image()
    for cfg in [{}, dict(chain="single"), dict(chain="xor"), dict(rounds=1), dict(rounds=2), dict(bidir=False),
                dict(perm="identity"), dict(sbox="identity"), dict(keystream="zero"), dict(keystream="aes"),
                dict(fixed_point=False), dict(kdf="split"), dict(screen=False), dict(verify=False), dict(mac=False),
                dict(nonce="fixed")]:
        enc, n, tag = H.encrypt(img, MK, kpw(), cfg)
        assert np.array_equal(H.decrypt(enc, MK, kpw(), n, tag, cfg), img), cfg


def test_round_trip_sizes():
    for h, w in [(1, 1), (2, 3), (17, 31), (128, 96)]:
        img = image(h, w, h * w)
        enc, n, tag = H.encrypt(img, MK, kpw())
        assert np.array_equal(H.decrypt(enc, MK, kpw(), n, tag), img)


def _rejects(*args):
    try:
        H.decrypt(*args)
    except H.AuthenticationError:
        return True
    return False


def test_rejections():
    img = image()
    enc, n, tag = H.encrypt(img, MK, kpw())
    bad = enc.copy()
    bad[3, 4, 1] ^= 1
    assert _rejects(bad, MK, kpw(), n, tag)                                   # modified cipher image
    assert _rejects(enc, MK, H.password_key(PW + "x", SALT), n, tag)          # wrong password
    assert _rejects(enc, bytes([MK[0] ^ 1]) + MK[1:], kpw(), n, tag)          # wrong key file
    assert _rejects(enc, MK, kpw(), bytes([n[0] ^ 1]) + n[1:], tag)           # wrong nonce


def test_new_nonce_each_time():
    img = image()
    e1, n1, _ = H.encrypt(img, MK, kpw())
    e2, n2, _ = H.encrypt(img, MK, kpw())
    assert n1 != n2 and (e1 != e2).mean() > 0.99


def test_one_bit_spreads_under_fixed_nonce():
    img = image(64, 64)
    e1 = H.encrypt(img, MK, kpw(), nonce=NONCE)[0]
    img2 = img.copy()
    img2[10, 20, 2] ^= 1
    e2 = H.encrypt(img2, MK, kpw(), nonce=NONCE)[0]
    assert (e1 != e2).mean() > 0.99


def test_screen_and_lattice_reference():
    sub = H.derive_subkeys(MK, kpw(), (512, 512), H.full_cfg())
    af, bf = H.select_parameters(sub, H.full_cfg())
    ks = H.henon_lattice(af, bf, H.chaos_key(sub, NONCE, H.full_cfg()), 8, 64, H.full_cfg())
    digest = hashlib.sha256(np.array([af, bf], dtype=np.int64).tobytes() + ks.tobytes()).hexdigest()
    assert digest == REFERENCE["lattice"], digest


def test_paper_cipher_image():
    from PIL import Image
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "imgs", "Lenna.png")
    if not os.path.exists(path):
        return
    img = np.array(Image.open(path).convert("RGB"))
    enc = H.encrypt(img, MK, kpw(), nonce=NONCE)[0]
    assert hashlib.sha256(enc.tobytes()).hexdigest() == REFERENCE["lenna"]


REFERENCE = {"lattice": "a5776a46990cb9a20600160647e53b5a178103ac478b475e0a265e8dbd5d52bc",
             "lenna": "88acafc82620a31c0721effe75de18ffddd28cd9916aa9b73c2f830b79ea2d04"}

if __name__ == "__main__":
    n = 0
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("ok ", name)
            n += 1
    print(n, "tests passed")
