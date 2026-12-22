"""NIST SP 800-22 driver: pass proportions AND p-value uniformity (both criteria of Section 4.2 of the
standard). Input: an .npz file whose array `seqs` has shape (m, 125000) uint8 (m packed 10^6-bit sequences).
Usage: python nist_runner.py in.npz out.json [workers]"""
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.special import gammaincc

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import sp80022 as T  # noqa: E402

ALPHA = 0.01


def _one(packed):
    e = np.unpackbits(packed)
    return T.run_all(e)


def summarize(per_seq):
    m_all = len(per_seq)
    rows = []
    for name, _ in T.TESTS:
        mats = [s[name] for s in per_seq if s.get(name) is not None]
        if not mats:
            rows.append(dict(test=name, statistics=0)); continue
        P = np.array(mats)                       # m x k
        m, k = P.shape
        p_hat = 1 - ALPHA
        min_prop = p_hat - 3 * math.sqrt(p_hat * (1 - p_hat) / m)
        props = (P >= ALPHA).mean(axis=0)
        unif = []
        for j in range(k):
            counts = np.histogram(P[:, j], bins=10, range=(0, 1))[0]
            chi = float(((counts - m / 10) ** 2 / (m / 10)).sum())
            unif.append(float(gammaincc(9 / 2, chi / 2)))
        unif = np.array(unif)
        rows.append(dict(test=name, sequences=m, statistics=k, passed=int((P >= ALPHA).sum()), total=int(P.size),
                         proportion=float((P >= ALPHA).mean()), min_proportion=min_prop,
                         prop_min_over_stats=float(props.min()), stats_prop_ok=int((props >= min_prop).sum()),
                         unif_min=float(unif.min()), stats_unif_ok=int((unif >= 1e-4).sum()),
                         unif_median=float(np.median(unif)),
                         verdict="pass" if (props >= min_prop).all() and (unif >= 1e-4).all() else "FAIL"))
    return dict(sequences=m_all, alpha=ALPHA, tests=rows)


def run_file(inp, out, workers=4):
    seqs = np.load(inp)["seqs"]
    with Pool(workers) as p:
        per_seq = p.map(_one, list(seqs), chunksize=1)
    res = summarize(per_seq)
    res["per_sequence"] = per_seq
    json.dump(res, open(out, "w"))
    return res


if __name__ == "__main__":
    r = run_file(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    for t in r["tests"]:
        print(t.get("test"), t.get("passed"), "/", t.get("total"), round(t.get("proportion", 0), 4),
              "unif_min", round(t.get("unif_min", 0), 5), t.get("verdict"))
