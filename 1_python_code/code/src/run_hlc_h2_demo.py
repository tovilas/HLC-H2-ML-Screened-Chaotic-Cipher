"""Encrypt and decrypt a folder of images with HLC-H2 and check that every decrypted image equals its input.

Usage:
    python3 run_hlc_h2_demo.py INPUT_DIR OUTPUT_DIR [--password "..."]

Creates, under OUTPUT_DIR:
    4_encrypted_images/<name>_Encrypted.png   cipher images (nonce and authentication tag stored in the PNG)
    4_encrypted_images/key_file/hlc_h2_key.json   one key file for the whole folder (secret: keep it apart)
    5_decrypted_images/<name>_Decrypted.png   decrypted images
    verification.csv                          per image: exact match, entropy, largest adjacent correlation, times
The master key, salt and nonces come from os.urandom, so every run gives new cipher images; decryption always
recovers the input exactly."""
import argparse, csv, glob, os, sys, time
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlc_h2 as H  # noqa: E402

DEMO_PASSWORD = "correct horse battery staple 2026"   # demonstration only; use your own password


def entropy(ch):
    p = np.bincount(ch.ravel(), minlength=256) / ch.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def max_adjacent_corr(img):
    r = []
    for c in range(3):
        x = img[:, :, c].astype(np.float64)
        for a, b in ((x[:, :-1], x[:, 1:]), (x[:-1, :], x[1:, :]), (x[:-1, :-1], x[1:, 1:])):
            r.append(abs(np.corrcoef(a.ravel(), b.ravel())[0, 1]))
    return max(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_dir"); ap.add_argument("output_dir"); ap.add_argument("--password", default=DEMO_PASSWORD)
    a = ap.parse_args()
    enc_dir = os.path.join(a.output_dir, "4_encrypted_images")
    key_dir = os.path.join(enc_dir, "key_file")
    dec_dir = os.path.join(a.output_dir, "5_decrypted_images")
    for d in (enc_dir, key_dir, dec_dir):
        os.makedirs(d, exist_ok=True)
    key, kpw = H.new_key(a.password)
    key_path = os.path.join(key_dir, "hlc_h2_key.json")
    H.save_key(key_path, key)
    key2, cfg = H.load_key(key_path)
    kpw2 = H.password_key(a.password, key2["salt"], cfg["pwd_kdf"])
    rows = []
    for path in sorted(glob.glob(os.path.join(a.input_dir, "*.png"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        img = np.array(Image.open(path).convert("RGB"))
        ep = os.path.join(enc_dir, stem + "_Encrypted.png")
        dp = os.path.join(dec_dir, stem + "_Decrypted.png")
        t = time.perf_counter(); H.encrypt_file(path, ep, key, kpw); te = time.perf_counter() - t
        t = time.perf_counter(); H.decrypt_file(ep, dp, key2, kpw2, cfg); td = time.perf_counter() - t
        enc = np.array(Image.open(ep).convert("RGB")); dec = np.array(Image.open(dp).convert("RGB"))
        ok = bool(np.array_equal(dec, img))
        rows.append(dict(image=stem, exact_match=ok, cipher_entropy_min=round(min(entropy(enc[:, :, c]) for c in range(3)), 4),
                         cipher_max_abs_corr=round(max_adjacent_corr(enc), 4), encrypt_s=round(te, 3), decrypt_s=round(td, 3)))
        print(stem, "exact" if ok else "MISMATCH")
    with open(os.path.join(a.output_dir, "verification.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    n_ok = sum(r["exact_match"] for r in rows)
    print(f"{n_ok}/{len(rows)} decrypted images equal their inputs")
    return 0 if n_ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
