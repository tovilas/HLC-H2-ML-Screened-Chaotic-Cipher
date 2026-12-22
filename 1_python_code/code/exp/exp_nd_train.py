"""Neural distinguishers (CPU, PyTorch), in the spirit of Gohr (CRYPTO 2019). Three settings:

  A  cipher image vs random   : 16x16 blocks of cipher images against blocks of uniform random bytes.
  B  keystream vs random      : 1,024-byte windows of the keystream against uniform random bytes.
  C  related plaintext, same key and nonce : 16x16 blocks of the difference between C(P) and C(P with one bit
     flipped) against the difference between C(P) and an independent uniform image (what an ideal cipher
     gives). Input: bit planes of the XOR difference and of the additive difference (mod 256).

Leakage control: A and C use 3-fold cross-validation over images (4 test images per fold, all their keys);
test images and test keys never occur in training. Validation (early stopping) uses key 5 of the training
images. B splits keys: 60 train, 10 validation, 30 test. Reported: test accuracy over all test blocks, Wilson
95% interval, one-sided exact binomial p-value against 0.5, ROC AUC, and a decision per cipher image / pair /
keystream (mean logit over all its blocks). Writes results/nd/<setting>_<scheme>.json."""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import binomtest, norm
from sklearn.metrics import roc_auc_score

from common2 import NAMES, RES, ROOT

DATA = os.environ.get("ND_DATA", os.path.join(ROOT, "..", "nd_data"))
torch.set_num_threads(int(os.environ.get("ND_THREADS", "4")))
B = 16                      # block side
TRAIN_PER_CLASS = int(os.environ.get("ND_TRAIN", "40000"))
EPOCHS = int(os.environ.get("ND_EPOCHS", "8"))
FOLDS = [NAMES[0::3], NAMES[1::3], NAMES[2::3]]
SCHEMES_A = ["hlc_h2", "aes_ctr"]
SCHEMES_C = ["hlc_h2", "single_tap", "fwd_only", "rounds2", "no_perm", "sbox_identity", "xor_chain", "aes_ctr",
             "aes_ctr_reused"]
GENS_B = ["hlc_h2", "aes_ctr", "urandom"]


# ---------------- model ----------------
class Res(nn.Module):
    def __init__(self, ch, conv, bn):
        super().__init__()
        self.f = nn.Sequential(conv(ch, ch, 3, padding=1), bn(ch), nn.ReLU(), conv(ch, ch, 3, padding=1), bn(ch))

    def forward(self, x):
        return torch.relu(x + self.f(x))


class Net(nn.Module):
    """1x1 bit-mixing layer, three residual blocks, global average and max pooling, small head."""
    def __init__(self, cin, dim=2, ch=24):
        super().__init__()
        conv, bn = (nn.Conv2d, nn.BatchNorm2d) if dim == 2 else (nn.Conv1d, nn.BatchNorm1d)
        self.stem = nn.Sequential(conv(cin, ch, 1), bn(ch), nn.ReLU())
        self.body = nn.Sequential(*[Res(ch, conv, bn) for _ in range(3)])
        self.head = nn.Sequential(nn.Linear(2 * ch, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        h = self.body(self.stem(x)).flatten(2)
        return self.head(torch.cat([h.mean(2), h.amax(2)], 1)).squeeze(1)


def bits(x, axis):
    """uint8 array -> {-1,+1} bit planes stacked on a new channel axis (MSB first)."""
    b = np.unpackbits(x[..., None], axis=-1).astype(np.int8) * 2 - 1         # (..., 8), int8 to save memory
    return np.moveaxis(b, -1, axis)


def blocks(img):
    """(512,512,3) uint8 -> (1024, 16, 16, 3) non-overlapping blocks."""
    h = img.shape[0] // B
    return img.reshape(h, B, h, B, 3).swapaxes(1, 2).reshape(-1, B, B, 3)


def feat_img(bl):
    """blocks (n,16,16,3) -> (n, 24, 16, 16)"""
    f = bits(bl, -1)                                  # (n,16,16,3,8)
    return np.ascontiguousarray(f.reshape(bl.shape[0], B, B, 24).transpose(0, 3, 1, 2))


def feat_pair(c1b, c2b):
    x = c1b ^ c2b
    a = (c2b.astype(np.int16) - c1b.astype(np.int16)) & 0xFF
    return np.concatenate([feat_img(x), feat_img(a.astype(np.uint8))], 1)


def feat_ks(w):
    """windows (n, L) uint8 -> (n, 8, L)"""
    return np.ascontiguousarray(bits(w, 1))


# ---------------- training / evaluation ----------------
def train(xtr, ytr, xva, yva, cin, dim, seed):
    torch.manual_seed(seed)
    net = Net(cin, dim)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    lossf = nn.BCEWithLogitsLoss()
    xtr_t, ytr_t = torch.from_numpy(xtr), torch.from_numpy(ytr.astype(np.float32))
    best, best_state, hist = 1e9, None, []
    g = torch.Generator().manual_seed(seed)
    for ep in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(ytr_t), generator=g)
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss = lossf(net(xtr_t[idx].float()), ytr_t[idx])
            loss.backward()
            opt.step()
        sched.step()
        lv = predict(net, xva)
        vl = float(lossf(torch.from_numpy(lv), torch.from_numpy(yva.astype(np.float32))))
        va = float(((lv > 0) == yva).mean())
        hist.append(dict(epoch=ep + 1, val_loss=vl, val_acc=va))
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, hist


@torch.no_grad()
def predict(net, x):
    net.eval()
    return np.concatenate([net(torch.from_numpy(x[i:i + 2048]).float()).numpy() for i in range(0, len(x), 2048)])


def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def summarize(logit, y, group_logit_pos, group_logit_neg):
    k = int(((logit > 0) == y).sum())
    n = len(y)
    gp, gn = np.asarray(group_logit_pos), np.asarray(group_logit_neg)
    gk = int((gp > 0).sum() + (gn <= 0).sum())
    gauc = float(roc_auc_score(np.r_[np.ones(len(gp)), np.zeros(len(gn))], np.r_[gp, gn]))
    return dict(n=n, correct=k, acc=k / n, ci=wilson(k, n),
                p=float(binomtest(k, n, 0.5, alternative="greater").pvalue),
                auc=float(roc_auc_score(y, logit)),
                groups=len(gp) + len(gn), group_correct=gk, group_acc=gk / (len(gp) + len(gn)), group_auc=gauc)


def subsample(x, n, rng):
    return x[rng.choice(len(x), min(n, len(x)), replace=False)] if len(x) > n else x


def setting_A(scheme, fold, seed):
    d = np.load(os.path.join(DATA, f"{scheme}.npz"))
    names, keys, c1 = d["names"], d["keys"], d["c1"]
    test = np.isin(names, FOLDS[fold])
    rng = np.random.default_rng(seed)
    tr = np.where(~test & (keys < 5))[0]
    va = np.where(~test & (keys == 5))[0]
    te = np.where(test)[0]

    def pos(idx):
        return np.concatenate([blocks(c1[i]) for i in idx])

    def neg(n):
        return rng.integers(0, 256, (n, B, B, 3), dtype=np.uint8)
    p_tr = subsample(pos(tr), TRAIN_PER_CLASS, rng)
    p_va = subsample(pos(va), 4000, rng)
    xtr = feat_img(np.concatenate([p_tr, neg(len(p_tr))]))
    ytr = np.r_[np.ones(len(p_tr)), np.zeros(len(p_tr))]
    xva = feat_img(np.concatenate([p_va, neg(len(p_va))]))
    yva = np.r_[np.ones(len(p_va)), np.zeros(len(p_va))]
    net, hist = train(xtr, ytr, xva, yva, 24, 2, seed)
    lp = [predict(net, feat_img(blocks(c1[i]))) for i in te]                 # every block of every test image
    ln = [predict(net, feat_img(neg(1024))) for _ in te]                       # equally many random images
    logit = np.concatenate(lp + ln)
    y = np.r_[np.ones(sum(map(len, lp))), np.zeros(sum(map(len, ln)))]
    r = summarize(logit, y, [v.mean() for v in lp], [v.mean() for v in ln])
    r["group_detail"] = [dict(image=str(names[i]), key=int(keys[i]), mean_logit=float(v.mean()),
                              block_acc=float((v > 0).mean())) for i, v in zip(te, lp)]
    r["random_mean_logit"] = [float(v.mean()) for v in ln]
    return r, hist, logit, y


def setting_C(scheme, fold, seed):
    d = np.load(os.path.join(DATA, f"{scheme}.npz"))
    names, keys, c1, c2 = d["names"], d["keys"], d["c1"], d["c2"]
    test = np.isin(names, FOLDS[fold])
    rng = np.random.default_rng(seed)
    tr = np.where(~test & (keys < 5))[0]
    va = np.where(~test & (keys == 5))[0]
    te = np.where(test)[0]

    def realpairs(idx):
        a = np.concatenate([np.tile(blocks(c1[i]), (c2.shape[1], 1, 1, 1)) for i in idx])
        b = np.concatenate([np.concatenate([blocks(c2[i, f]) for f in range(c2.shape[1])]) for i in idx])
        return a, b

    def feats(idx, n):
        a, b = realpairs(idx)
        sel = rng.choice(len(a), min(n, len(a)), replace=False)
        a, b = a[sel], b[sel]
        a2 = np.concatenate([blocks(c1[i]) for i in idx])
        a2 = a2[rng.choice(len(a2), len(a), replace=True)]
        u = rng.integers(0, 256, a2.shape, dtype=np.uint8)
        return (np.concatenate([feat_pair(a, b), feat_pair(a2, u)]), np.r_[np.ones(len(a)), np.zeros(len(a))])
    xtr, ytr = feats(tr, TRAIN_PER_CLASS)
    xva, yva = feats(va, 4000)
    net, hist = train(xtr, ytr, xva, yva, 48, 2, seed)
    lp, ln, det = [], [], []
    for i in te:
        b1 = blocks(c1[i])
        for f in range(c2.shape[1]):
            lp.append(predict(net, feat_pair(b1, blocks(c2[i, f]))))
            ln.append(predict(net, feat_pair(b1, rng.integers(0, 256, b1.shape, dtype=np.uint8))))
            det.append(dict(image=str(names[i]), key=int(keys[i]), flip=f, mean_logit=float(lp[-1].mean()),
                            block_acc=float((lp[-1] > 0).mean())))
    logit = np.concatenate(lp + ln)
    y = np.r_[np.ones(sum(map(len, lp))), np.zeros(sum(map(len, ln)))]
    r = summarize(logit, y, [v.mean() for v in lp], [v.mean() for v in ln])
    r["group_detail"] = det
    r["random_mean_logit"] = [float(v.mean()) for v in ln]
    return r, hist, logit, y


L = 1024


def setting_B(gen, seed):
    ks = np.load(os.path.join(DATA, f"ks_{gen}.npz"))["ks"]                 # (100, 524288)
    rng = np.random.default_rng(seed)
    win = ks.reshape(ks.shape[0], -1, L)                                      # (100, 512, 1024)
    tr, va, te = win[:60].reshape(-1, L), win[60:70].reshape(-1, L), win[70:]
    p_tr = subsample(tr, TRAIN_PER_CLASS, rng)
    p_va = subsample(va, 4000, rng)

    def neg(n):
        return rng.integers(0, 256, (n, L), dtype=np.uint8)
    xtr = feat_ks(np.concatenate([p_tr, neg(len(p_tr))]))
    ytr = np.r_[np.ones(len(p_tr)), np.zeros(len(p_tr))]
    xva = feat_ks(np.concatenate([p_va, neg(len(p_va))]))
    yva = np.r_[np.ones(len(p_va)), np.zeros(len(p_va))]
    net, hist = train(xtr, ytr, xva, yva, 8, 1, seed)
    lp = [predict(net, feat_ks(te[k])) for k in range(len(te))]
    ln = [predict(net, feat_ks(neg(te.shape[1]))) for _ in range(len(te))]
    logit = np.concatenate(lp + ln)
    y = np.r_[np.ones(sum(map(len, lp))), np.zeros(sum(map(len, ln)))]
    return summarize(logit, y, [v.mean() for v in lp], [v.mean() for v in ln]), hist, logit, y


def pool_folds(parts):
    logit = np.concatenate([p[2] for p in parts])
    y = np.concatenate([p[3] for p in parts])
    k = int(((logit > 0) == y).sum())
    n = len(y)
    gk = sum(p[0]["group_correct"] for p in parts)
    gn = sum(p[0]["groups"] for p in parts)
    return dict(n=n, correct=k, acc=k / n, ci=wilson(k, n), p=float(binomtest(k, n, 0.5, alternative="greater").pvalue),
                auc=float(roc_auc_score(y, logit)), groups=gn, group_correct=gk, group_acc=gk / gn,
                group_p=float(binomtest(gk, gn, 0.5, alternative="greater").pvalue),
                folds=[{k: v for k, v in p[0].items() if k not in ("group_detail", "random_mean_logit")} for p in parts],
                group_detail=sum((p[0].get("group_detail", []) for p in parts), []),
                random_mean_logit=sum((p[0].get("random_mean_logit", []) for p in parts), []),
                hist=[p[1] for p in parts])


def run_job(job):
    """job = 'A:base', 'B:hardened', 'C:v5', ...; writes results/nd/<s>_<name>.json"""
    s, name = job.split(":")
    jobs = SCHEMES_A if s == "A" else (GENS_B if s == "B" else SCHEMES_C)
    j = jobs.index(name)
    t0 = time.time()
    if s == "B":
        parts = [setting_B(name, 100 + j)]
    else:
        f = setting_A if s == "A" else setting_C
        parts = [f(name, fold, 1000 * (s == "C") + 10 * j + fold) for fold in range(3)]
    r = pool_folds(parts)
    r["seconds"] = time.time() - t0
    r["train_per_class"], r["epochs"] = TRAIN_PER_CLASS, EPOCHS
    os.makedirs(os.path.join(RES, "nd"), exist_ok=True)
    json.dump(r, open(os.path.join(RES, "nd", f"{s}_{name}.json"), "w"), indent=1)
    print(s, name, "acc %.4f [%.4f, %.4f] p=%.2e auc %.4f  groups %d/%d  %.0fs" % (
        r["acc"], *r["ci"], r["p"], r["auc"], r["group_correct"], r["groups"], r["seconds"]), flush=True)


ALL_JOBS = ([f"C:{n}" for n in SCHEMES_C] + [f"A:{n}" for n in SCHEMES_A] + [f"B:{n}" for n in GENS_B])

if __name__ == "__main__":
    # run_all.sh starts four of these in parallel with ND_THREADS=1, each with a share of ALL_JOBS
    for job in (sys.argv[1:] or ALL_JOBS):
        run_job(job)
