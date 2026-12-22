"""Train the parameter screen of HLC-H2 (stage 3) and write src/hlc_h2_screen.json.

Data: Henon parameter candidates drawn exactly as the cipher draws them (32-bit uniform u_a, u_b mapped to
a in [1.00, 1.42], b in [0.10, 0.34]); label = largest Lyapunov exponent of the 30-bit fixed-point orbit,
minimum over two random starts (escape -> -0.5, values clipped to [-0.5, 0.6]).
Model: 2-16-16-1 ReLU regression network (scikit-learn MLPRegressor, Adam), inputs u_a/2^16, u_b/2^16 in
[0, 1). The weights are then rounded to integers (scale 2^12) so that inference is exact integer arithmetic.
Threshold: the lowest predicted exponent at which, on a separate validation set, at least 97 % of the
accepted candidates pass the exact orbit check of stage 4 (8 starts) (rule fixed before any test-set run).
Splits: train 60,000, validation 3,000 (separate random draws, seeds 1 and 2). Test sets are drawn by
exp_screen.py with other seeds."""
import json, os, sys, time
import numpy as np
from sklearn.neural_network import MLPRegressor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import hlc_h2 as H

def draw(n, seed):
    rs = np.random.RandomState(seed)
    ua = rs.randint(0, 2**32, size=n, dtype=np.uint64).astype(object)
    ub = rs.randint(0, 2**32, size=n, dtype=np.uint64).astype(object)
    af = np.array([H.A_LO_F + ((int(u) * H.A_SPAN_F) >> 32) for u in ua], dtype=np.int64)
    bf = np.array([H.B_LO_F + ((int(u) * H.B_SPAN_F) >> 32) for u in ub], dtype=np.int64)
    return np.array([int(u) >> 16 for u in ua]), np.array([int(u) >> 16 for u in ub]), af, bf

def lyap_float(af, bf, seed, steps=2000, skip=300):
    F, ONE = H.F, H.ONE
    rs = np.random.RandomState(seed)
    a, b = af / ONE, bf / ONE
    x = (rs.uniform(-.25, .25, af.size) * ONE).astype(np.int64); y = (rs.uniform(-.25, .25, af.size) * ONE).astype(np.int64)
    vx = np.ones(af.size); vy = np.zeros(af.size); tot = np.zeros(af.size); esc = np.zeros(af.size, bool)
    for k in range(steps):
        jx = -2 * a * (x / ONE) * vx + vy; jy = b * vx
        x, y = y + ONE - ((af * ((x * x) >> F)) >> F), (bf * x) >> F
        esc |= np.abs(x) >= H.BOUND
        x = np.where(esc, 0, x); y = np.where(esc, 0, y)
        nr = np.hypot(jx, jy); nr = np.where(nr == 0, 1e-300, nr); vx, vy = jx / nr, jy / nr
        if k >= skip: tot += np.log(nr)
    lam = tot / (steps - skip); lam[esc] = -0.5
    return np.clip(lam, -0.5, 0.6)

def quantize(m):
    W1 = np.round(m.coefs_[0].T * 2**12).astype(np.int64); b1 = np.round(m.intercepts_[0] * 2**28).astype(np.int64)
    W2 = np.round(m.coefs_[1].T * 2**12).astype(np.int64); b2 = np.round(m.intercepts_[1] * 2**26).astype(np.int64)
    W3 = np.round(m.coefs_[2].T * 2**12).astype(np.int64); b3 = np.round(m.intercepts_[2] * 2**24).astype(np.int64)
    return dict(W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3)

if __name__ == "__main__":
    t = time.time()
    ua, ub, af, bf = draw(60000, 1)
    lam = np.minimum(lyap_float(af, bf, 11), lyap_float(af, bf, 12))
    X = np.stack([ua, ub], 1) / 65536.0
    m = MLPRegressor(hidden_layer_sizes=(16, 16), activation="relu", max_iter=400, random_state=0,
                     learning_rate_init=3e-3, batch_size=256, early_stopping=True, n_iter_no_change=20).fit(X, lam)
    q = quantize(m)
    H._screen = {k: v for k, v in q.items()}
    pred_int = H.screen_predict(ua, ub) / 2**24
    print("train R2 float %.3f  int-vs-float max diff %.4f" % (m.score(X, lam), np.abs(pred_int - m.predict(X)).max()))
    # validation: exact check
    va, vb, vaf, vbf = draw(3000, 2)
    rs = np.random.RandomState(3)
    ok = []
    for i in range(len(va)):
        st = [(int(rs.randint(0, 2**31)) % (H.ONE // 2) - H.ONE // 4, int(rs.randint(0, 2**31)) % (H.ONE // 2) - H.ONE // 4)
              for _ in range(H.VERIFY_STARTS)]
        ok.append(H.verify_multi(int(vaf[i]), int(vbf[i]), st)[0])
    ok = np.array(ok)
    p = H.screen_predict(va, vb)
    best = None
    for th in np.sort(np.unique(p)):
        acc = p >= th
        if acc.sum() < 30: break
        if ok[acc].mean() >= 0.97:
            best = int(th); break
    acc = p >= best
    print("validation: exact pass rate %.3f; threshold %.3f -> accept %.3f, precision %.3f, recall %.3f" %
          (ok.mean(), best / 2**24, acc.mean(), ok[acc].mean(), (acc & ok).sum() / ok.sum()))
    out = {k: v.tolist() for k, v in q.items()}
    out.update(threshold=best, note="HLC-H2 parameter screen; trained by exp/train_screen.py",
               train_r2=float(m.score(X, lam)), val_pass_rate=float(ok.mean()), val_accept=float(acc.mean()),
               val_precision=float(ok[acc].mean()), val_recall=float((acc & ok).sum() / ok.sum()))
    json.dump(out, open(os.path.join(HERE, "..", "src", "hlc_h2_screen.json"), "w"))
    print("time %.0f s" % (time.time() - t))
