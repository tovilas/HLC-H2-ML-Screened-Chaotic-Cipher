"""Stages 3 and 4 (learned parameter screen, exact orbit verification). Writes results/screen.json.
  testset  5,000 fresh candidates (seed 7): screen decision vs the exact check (precision, recall), and the
           agreement of the integer network with the floating-point network it was rounded from
  keys     1,000 random keys, four settings (screen+verify, screen only, verify only, neither): exact checks
           per key, selection time, Lyapunov exponent of the chosen (a, b), and whether the chosen
           parameters are weak: the exact check fails from an independent start, or more than 1 % of 256 keystream lanes
           escape or repeats a state within 1,024 steps; also the share of 256 lanes that fail."""
import json, os, statistics, sys, time
from multiprocessing import Pool
import numpy as np
from common2 import H, RES, entropy_bytes
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_screen import draw, lyap_float

SETTINGS = {"screen+verify": dict(screen=True, verify=True), "screen only": dict(screen=True, verify=False),
            "verify only": dict(screen=False, verify=True), "neither": dict(screen=False, verify=False)}


def testset():
    ua, ub, af, bf = draw(5000, 7)
    rs = np.random.RandomState(8)
    ok = []
    for i in range(len(ua)):
        st = [(int(rs.randint(0, 2**31)) % (H.ONE // 2) - H.ONE // 4, int(rs.randint(0, 2**31)) % (H.ONE // 2) - H.ONE // 4)
              for _ in range(H.VERIFY_STARTS)]
        ok.append(H.verify_multi(int(af[i]), int(bf[i]), st)[0])
    ok = np.array(ok)
    acc = np.asarray(H.screen_accepts(ua, ub))
    lam = np.minimum(lyap_float(af, bf, 21), lyap_float(af, bf, 22))
    return dict(n=int(len(ua)), exact_pass=float(ok.mean()), accept=float(acc.mean()), precision=float(ok[acc].mean()),
                recall=float((acc & ok).sum() / ok.sum()), lyap_mean_accepted=float(lam[acc].mean()),
                lyap_mean_exact_pass=float(lam[ok].mean()), lyap_mean_all=float(lam.mean()),
                grid=dict(a=(af / H.ONE).tolist()[:2000], b=(bf / H.ONE).tolist()[:2000], ok=ok.tolist()[:2000],
                          acc=acc.tolist()[:2000], lam=lam.tolist()[:2000]))


def one_key(i):
    sub = dict(param=H.hashlib.sha256(b"screen test key %d" % i).digest())
    out = dict(key=i)
    for name, c in SETTINGS.items():
        cfg = H.full_cfg(c)
        rep = {}
        t = time.perf_counter()
        af, bf = H.select_parameters(sub, cfg, report=rep)
        dt = time.perf_counter() - t
        d = H.hashlib.sha256(b"independent start %d" % i).digest()
        x0 = (int.from_bytes(d[0:4], "big") * (H.ONE // 2) >> 32) - H.ONE // 4
        y0 = (int.from_bytes(d[4:8], "big") * (H.ONE // 2) >> 32) - H.ONE // 4
        ok, why, lam = H.verify_orbit(af, bf, x0, y0)
        rs = np.random.RandomState(i)
        xs = (rs.randint(0, H.ONE // 2, 256) - H.ONE // 4).astype(np.int64)
        ys = (rs.randint(0, H.ONE // 2, 256) - H.ONE // 4).astype(np.int64)
        ks, bad = H._lattice_fixed(af, bf, xs, ys, 1024, True)
        ent = float(np.mean([entropy_bytes(ks[:, l]) for l in range(256)]))
        out[name] = dict(a=af / H.ONE, b=bf / H.ONE, verifications=rep["verifications"], screen_rejected=rep["screen_rejected"],
                         time=dt, indep_ok=bool(ok), indep_reason=why, lyap=float(lam), bad_lanes=int(bad.sum()),
                         lane_entropy=ent, bad_lane_frac=float(bad.mean()), weak=bool((not ok) or bad.mean() > 0.01))
    return out


if __name__ == "__main__":
    t0 = time.time()
    with Pool(4) as p:
        keys = p.map(one_key, range(1000), chunksize=10)
    ts = testset()
    summ = {}
    for name in SETTINGS:
        v = [k[name] for k in keys]
        summ[name] = dict(weak=int(sum(x["weak"] for x in v)), keys=len(v),
                          verifications_mean=float(np.mean([x["verifications"] for x in v])),
                          time_median_ms=float(statistics.median([x["time"] for x in v]) * 1000),
                          time_mean_ms=float(np.mean([x["time"] for x in v]) * 1000),
                          lyap_mean=float(np.mean([x["lyap"] for x in v if x["lyap"] > -1])),
                          lane_entropy_weak=float(np.mean([x["lane_entropy"] for x in v if x["weak"]])) if any(x["weak"] for x in v) else None,
                          lane_entropy_ok=float(np.mean([x["lane_entropy"] for x in v if not x["weak"]])))
    json.dump(dict(testset=ts, summary=summ, keys=keys, screen_file=json.load(open(H.SCREEN_FILE))), open(os.path.join(RES, "screen.json"), "w"),
              default=lambda o: o.item())
    print(json.dumps(summ, indent=1)); print({k: v for k, v in ts.items() if k != "grid"}); print("%.0f s" % (time.time() - t0))
