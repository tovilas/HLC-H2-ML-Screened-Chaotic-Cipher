"""NIST SP 800-22 inputs: 100 keystream sequences of 10^6 bits (100 random keys, one nonce each; bytes taken
step by step over all 1,536 lanes), 100 AES-256-CTR keystream sequences, and 72 sequences from the 12 HLC-H2
cipher images (6 per image). Then runs nist_runner.py on each file."""
import os, subprocess, sys
import numpy as np
from common2 import H, MASTER, NAMES, RES, kpw, load, nonce_for

if __name__ == "__main__":
    d = os.path.join(RES, "nist"); os.makedirs(d, exist_ok=True)
    cfg = H.full_cfg()
    seqs = []
    for i in range(100):
        mk = H.hashlib.sha256(b"nist key %d" % i).digest()
        st = H.key_setup(mk, kpw(), (512, 512), cfg)
        seqs.append(H.masks_for(st, nonce_for("nist", i), (512, 512), cfg).reshape(-1)[:125000])
        H._setup_cache.clear()
    np.savez(os.path.join(d, "ks_hlc_h2.npz"), seqs=np.array(seqs))
    aes = [H.aes_keystream(H.hashlib.sha256(b"nist aes %d" % i).digest(), 1, 125000).reshape(-1) for i in range(100)]
    np.savez(os.path.join(d, "ks_aes_ctr.npz"), seqs=np.array(aes))
    img_seqs = []
    for n in NAMES:
        enc = H.encrypt(load(n), MASTER, kpw(), nonce=nonce_for("nist img", n))[0].reshape(-1)
        img_seqs += [enc[k * 125000:(k + 1) * 125000] for k in range(6)]
    np.savez(os.path.join(d, "img_hlc_h2.npz"), seqs=np.array(img_seqs))
    here = os.path.dirname(os.path.abspath(__file__))
    for f in ("ks_hlc_h2", "ks_aes_ctr", "img_hlc_h2"):
        subprocess.run([sys.executable, os.path.join(here, "nist_runner.py"), os.path.join(d, f + ".npz"),
                        os.path.join(d, f + ".json"), "4"], check=True)
