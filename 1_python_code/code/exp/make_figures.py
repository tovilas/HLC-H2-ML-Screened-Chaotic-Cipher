"""Figures of the HLC-H2 paper.
fig1_overview.png   overview: key setup, encryption, evaluation
fig6_corr.png       adjacent-pixel correlation of Peppers, plain and cipher (red channel)
fig2_screen.png     the learned parameter screen (needs results/screen.json)
fig3_images.png     the 12 test images, their HLC-H2 cipher images and histograms (keys of exp_main.py)
fig4_nd.png         neural-distinguisher accuracy with Wilson 95% intervals (needs results/nd/*.json)
fig5_architecture.png  architecture: how the cipher is built, with the machine-learning stage"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from common2 import H, LABEL, MASTER, NAMES, RES, kpw, load, nonce_for

FIG = os.path.join(RES, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})


def box(ax, x, y, w, h, text, fc="#eef3fa", ec="#2a5d9f", fs=6.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#444", lw=0.8))


def frame(ax, x, y, w, h, title, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", fc="none", ec=ec, lw=1.0, ls="--"))
    ax.text(x + 0.08, y + h - 0.06, title, ha="left", va="top", fontsize=7, weight="bold", color=ec)


def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6.6); ax.axis("off")
    inp = dict(fc="#fdf3e7", ec="#b5651d"); k1 = dict(fc="#eef7ee", ec="#2e7d32"); ml = dict(fc="#fff4cc", ec="#b8860b")
    k2 = dict(fc="#eef3fa", ec="#2a5d9f"); ev = dict(fc="#f3eefa", ec="#6a3d9a")
    # (a) key setup
    frame(ax, 0.02, 3.55, 4.6, 3.0, "(a) Key setup, once per key file (Algorithm 1)", "#2e7d32")
    box(ax, 0.12, 5.55, 1.05, 0.5, "password $P$,\nsalt $\\sigma$", **inp)
    box(ax, 0.12, 4.75, 1.05, 0.5, "master key\n$K_m$ (256 bit)", **inp)
    box(ax, 1.4, 5.55, 1.2, 0.5, "$K_{pw}$ = scrypt", **k1)
    box(ax, 1.4, 4.65, 1.2, 0.7, "HMAC extract,\nSP 800-108\nsubkeys", **k1)
    box(ax, 2.85, 5.6, 1.65, 0.5, "candidate $(a,b)_i$\nfrom $k_{param}$", **k1)
    box(ax, 2.85, 4.85, 1.65, 0.55, "learned screen:\ninteger net, $\\hat\\lambda\\geq\\tau$", **ml)
    box(ax, 2.85, 4.1, 1.65, 0.55, "exact check, 8 starts:\nbound, cycle, $\\lambda>0.1$", **k1)
    box(ax, 0.12, 3.7, 1.25, 0.6, "Logistic S-box $S$\nfrom $k_{sbox}$", **k1)
    box(ax, 1.5, 3.7, 1.2, 0.6, "permutations\n$\\pi_1,\\pi_2$ (SHAKE)", **k1)
    arrow(ax, 1.17, 5.8, 1.4, 5.8); arrow(ax, 1.17, 5.0, 1.4, 5.0); arrow(ax, 2.0, 5.55, 2.0, 5.35)
    arrow(ax, 2.6, 5.1, 2.85, 5.8); arrow(ax, 3.67, 5.6, 3.67, 5.4); arrow(ax, 3.67, 4.85, 3.67, 4.65)
    arrow(ax, 1.7, 4.65, 0.8, 4.3); arrow(ax, 2.1, 4.65, 2.1, 4.3)
    ax.text(3.67, 3.98, "reject → $i+1$;  accept → $(a,b)$", fontsize=5.8, ha="center", va="top", color="#2e7d32")
    # (b) encryption
    frame(ax, 4.75, 3.55, 5.22, 3.0, "(b) Encryption of one image (Algorithm 2)", "#2a5d9f")
    box(ax, 4.85, 5.6, 1.05, 0.5, "fresh nonce\n$\\nu$ (128 bit)", **inp)
    box(ax, 6.1, 5.6, 1.85, 0.5, "$3h$ Hénon lanes (1,536),\n$(a,b)$, 30-bit fixed point", **k2)
    box(ax, 8.15, 5.6, 1.7, 0.5, "lane check; masks\n$m^{(1)},\\dots,m^{(6)}$", **k2)
    box(ax, 4.85, 4.7, 1.05, 0.5, "plain image\n$I$", **inp)
    box(ax, 6.1, 4.7, 1.1, 0.5, "round 1:\nfwd + bwd", **k2)
    box(ax, 7.35, 4.7, 0.55, 0.5, "$\\pi_1$", **k2)
    box(ax, 8.05, 4.7, 0.85, 0.5, "round 2", **k2)
    box(ax, 9.05, 4.7, 0.8, 0.5, "$\\pi_2$, rd 3", **k2)
    box(ax, 6.1, 3.75, 3.75, 0.6, "each pass: two-tap chain along every lane,\n$Y_j=(S[(X_j+Y_{j-1}+m_j)$ mod 256$]+Y_{j-2})$ mod 256\ntag $T$ = HMAC($k_{mac}$, header $\\Vert \\nu\\Vert C$)", fs=5.8, **k2)
    box(ax, 4.85, 3.75, 1.05, 0.6, "output\n$(C, \\nu, T)$", **inp)
    arrow(ax, 5.9, 5.85, 6.1, 5.85); arrow(ax, 7.95, 5.85, 8.15, 5.85); arrow(ax, 5.9, 4.95, 6.1, 4.95)
    arrow(ax, 7.2, 4.95, 7.35, 4.95); arrow(ax, 7.9, 4.95, 8.05, 4.95); arrow(ax, 8.9, 4.95, 9.05, 4.95)
    arrow(ax, 9.0, 5.6, 8.5, 5.2); arrow(ax, 9.45, 4.7, 9.45, 4.35); arrow(ax, 6.1, 4.05, 5.9, 4.05)
    ax.plot([4.5, 4.69, 4.69, 5.97], [4.4, 4.4, 5.4, 5.4], color="#444", lw=0.8); arrow(ax, 5.97, 5.4, 6.2, 5.6)
    ax.text(5.3, 5.33, "$(a,b)$", fontsize=5.8, ha="center", va="top", color="#444")
    # (c) evaluation
    frame(ax, 0.02, 0.05, 9.95, 3.3, "(c) Evaluation (Section 5)", "#6a3d9a")
    items = [("Ablation\nHLC-H2, 16 ablated variants\nand 1 AES-CTR control;\ngeneric + one test per stage", 0.15),
             ("Learned screen\n5,000 test candidates;\n1,000 keys under\nfour settings", 2.15),
             ("Neural distinguishers\nA: cipher blocks, B: keystream,\nC: same key and nonce pairs;\nsplit by image and key", 4.15),
             ("Standard tests\nentropy, χ², correlation,\nNPCR/UACI (Wu), keys,\nnoise, occlusion, NIST", 6.15),
             ("Reference\nAES-256-GCM\nand AES-CTR;\nspeed", 8.15)]
    for t, x in items:
        box(ax, x, 1.4, 1.7, 1.55, t, fs=5.9, **ev)
    box(ax, 0.15, 0.25, 9.7, 0.8, "12 test images (512 × 512 RGB), fixed experiment keys and nonces, every number regenerated by the scripts of the package;\n"
                                "decision rules fixed in advance: Wu et al. critical values (α = 0.05), exact binomial tests, Wilson 95% intervals", **inp)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    fig.savefig(os.path.join(FIG, "fig1_overview.png"), dpi=250); plt.close(fig)


def fig2():
    sc = json.load(open(os.path.join(RES, "screen.json")))
    gd = sc["testset"]["grid"]
    a, b, ok = np.array(gd["a"]), np.array(gd["b"]), np.array(gd["ok"])
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]
    ua, ub = np.meshgrid(np.arange(0, 65536, 256), np.arange(0, 65536, 256))
    acc = np.asarray(H.screen_accepts(ua.ravel(), ub.ravel())).reshape(ua.shape)
    A_ = H.A_LO + ua / 65536 * (H.A_HI - H.A_LO); B_ = H.B_LO + ub / 65536 * (H.B_HI - H.B_LO)
    ax.contourf(A_, B_, acc.astype(float), levels=[0.5, 1.5], colors=["#fff1b8"])
    ax.contour(A_, B_, acc.astype(float), levels=[0.5], colors=["#b8860b"], linewidths=0.8)
    ax.scatter(a[~ok], b[~ok], s=2, c="0.55", label="fails exact check", lw=0)
    ax.scatter(a[ok], b[ok], s=2, c="#2a5d9f", label="passes exact check", lw=0)
    ax.set_xlabel("$a$"); ax.set_ylabel("$b$"); ax.set_title("(a) candidates and the screen's accepted region (shaded)", fontsize=7.5)
    ax.legend(fontsize=6, loc="lower left", markerscale=3, frameon=True)
    ax = axs[1]
    names = ["screen+verify", "verify only", "screen only", "neither"]
    lab = ["screen +\ncheck", "check\nonly", "screen\nonly", "neither"]
    w = [sc["summary"][n]["weak"] for n in names]
    lam = [sc["summary"][n]["lyap_mean"] for n in names]
    bars = ax.bar(range(4), w, color=["#2e7d32", "#2a5d9f", "#b8860b", "0.5"])
    ax.set_yscale("symlog", linthresh=1); ax.set_ylim(0, 2000)
    for i, (v, l) in enumerate(zip(w, lam)):
        ax.text(i, max(v, 0) * 1.15 + 0.3, f"{v}\nλ̄={l:.3f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=6.5)
    ax.set_ylabel("weak keys of 1,000"); ax.set_title("(b) weak keys and mean Lyapunov exponent", fontsize=7.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_screen.png"), dpi=250); plt.close(fig)


def fig3():
    YMAX = 1.6
    fig = plt.figure(figsize=(7.2, 6.9))
    gs = fig.add_gridspec(7, 6, height_ratios=[1, 1, 0.6, 0.12, 1, 1, 0.6], left=0.03, right=0.995, top=0.975, bottom=0.025,
                          wspace=0.07, hspace=0.12)
    letters = iter("abcdefghijkl")
    for idx, n in enumerate(NAMES):
        g, k = divmod(idx, 6); r0 = 4 * g
        a_p, a_c, a_h = fig.add_subplot(gs[r0, k]), fig.add_subplot(gs[r0 + 1, k]), fig.add_subplot(gs[r0 + 2, k])
        img = load(n)
        n0 = nonce_for(n, 0)
        enc, _, tag = H.encrypt(img, MASTER, kpw(), nonce=n0)
        assert np.array_equal(H.decrypt(enc, MASTER, kpw(), n0, tag), img)
        a_p.imshow(img); a_p.axis("off"); a_p.set_title(f"({next(letters)}) {LABEL[n]}", fontsize=7, pad=2)
        a_c.imshow(enc); a_c.axis("off")
        hp = np.bincount(img.ravel(), minlength=256) / img.size * 100
        hc = np.bincount(enc.ravel(), minlength=256) / enc.size * 100
        a_h.fill_between(np.arange(256), np.minimum(hp, YMAX), color="0.55", lw=0, label="plain")
        a_h.plot(np.arange(256), hc, color="#b2182b", lw=0.8, label="cipher")
        a_h.set_xlim(0, 255); a_h.set_ylim(0, YMAX)
        a_h.set_xticks([0, 128, 255]); lb = a_h.set_xticklabels(["0", "128", "255"]); lb[0].set_ha("left"); lb[-1].set_ha("right")
        a_h.tick_params(labelsize=5, length=2, pad=1)
        if k == 0:
            a_h.set_yticks([0, 0.8, 1.6]); a_h.set_yticklabels(["0", "0.8", "1.6%"])
            for a, t in ((a_p, "plain"), (a_c, "cipher")):
                a.text(-0.06, 0.5, t, rotation=90, fontsize=7, va="center", ha="right", transform=a.transAxes)
        else:
            a_h.set_yticks([])
        if idx == 5:
            a_h.legend(fontsize=5, frameon=False, loc="upper right", handlelength=1)
        for sp in ("top", "right"):
            a_h.spines[sp].set_visible(False)
    fig.savefig(os.path.join(FIG, "fig3_images.png"), dpi=220); plt.close(fig)


def fig4():
    rows = [("A", "hlc_h2", "A: HLC-H2 cipher images"), ("A", "aes_ctr", "A: AES-CTR cipher images"),
            ("B", "hlc_h2", "B: HLC-H2 keystream"), ("B", "aes_ctr", "B: AES-CTR keystream"), ("B", "urandom", "B: os.urandom"),
            ("C", "hlc_h2", "C: HLC-H2"), ("C", "aes_ctr", "C: AES-CTR, fresh key"), ("C", "single_tap", "C: single-tap chaining"),
            ("C", "fwd_only", "C: forward pass only"), ("C", "rounds2", "C: two rounds"), ("C", "no_perm", "C: no permutation"),
            ("C", "sbox_identity", "C: identity S-box"), ("C", "xor_chain", "C: XOR chaining"), ("C", "aes_ctr_reused", "C: AES-CTR, nonce reused")]
    data = []
    for s, n, lab in rows:
        p = os.path.join(RES, "nd", f"{s}_{n}.json")
        if os.path.exists(p):
            r = json.load(open(p)); data.append((lab, r["acc"] * 100, r["ci"][0] * 100, r["ci"][1] * 100))
    fig, ax = plt.subplots(figsize=(5.6, 0.24 * len(data) + 0.8))
    y = np.arange(len(data))[::-1]
    for yy, (lab, acc, lo, hi) in zip(y, data):
        col = "#b2182b" if lo > 50.5 else "#2a5d9f"
        ax.plot([lo, hi], [yy, yy], color=col, lw=2); ax.plot(acc, yy, "o", color=col, ms=3)
        ax.text(101, yy, f"{acc:.2f} %", va="center", fontsize=7)
    ax.axvline(50, color="0.4", lw=0.8, ls="--")
    ax.set_yticks(y); ax.set_yticklabels([d[0] for d in data], fontsize=7.5)
    ax.set_xlim(45, 100); ax.set_xlabel("test accuracy (%) with Wilson 95% interval; 50 % = chance")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_nd.png"), dpi=250); plt.close(fig)


def fig5():
    """Architecture of HLC-H2: offline training of the learned screen, key setup, encryption."""
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ax.set_xlim(0, 12); ax.set_ylim(0, 10.6); ax.axis("off")
    io = dict(fc="#fdf3e7", ec="#b5651d"); ml = dict(fc="#fff1b8", ec="#b8860b"); ks = dict(fc="#eef7ee", ec="#2e7d32")
    en = dict(fc="#eef3fa", ec="#2a5d9f"); fs = 6.3
    frame(ax, 0.05, 2.3, 3.6, 8.2, "Phase 0 (offline, once):\nbuilding the learned screen", "#b8860b")
    frame(ax, 3.85, 0.05, 4.0, 10.45, "Phase 1: key setup\n(once per key file)", "#2e7d32")
    frame(ax, 8.05, 0.05, 3.9, 10.45, "Phase 2: encryption\n(once per image)", "#2a5d9f")
    # phase 0
    p0 = ["60,000 random candidates\n$(a,b)$ in the key range",
          "label: Lyapunov exponent of\nthe fixed-point Hénon orbit",
          "train 2-16-16-1 regression\nnetwork (ReLU, Adam)",
          "round weights to integers\n(scale $2^{12}$): exact inference",
          "set threshold $\\tau$ on a validation\nset (97% precision vs exact check)"]
    y = 8.85
    for i, t in enumerate(p0):
        box(ax, 0.25, y - i * 1.25, 3.2, 0.85, t, fs=fs, **ml)
        if i:
            arrow(ax, 1.85, y - i * 1.25 + 1.25, 1.85, y - i * 1.25 + 0.85)
    box(ax, 0.25, 2.55, 3.2, 0.75, "integer screen $\\hat\\lambda(u_a,u_b)$ and $\\tau$,\nshipped with the cipher", fs=fs, **ml)
    arrow(ax, 1.85, y - 4 * 1.25, 1.85, 3.3)
    # phase 1
    box(ax, 4.0, 9.0, 1.75, 0.65, "password $P$,\nsalt $\\sigma$", fs=fs, **io)
    box(ax, 5.95, 9.0, 1.75, 0.65, "master key $K_m$\n(key file)", fs=fs, **io)
    box(ax, 4.0, 8.0, 1.75, 0.65, "$K_{pw}$ = scrypt", fs=fs, **ks)
    box(ax, 5.95, 7.9, 1.75, 0.85, "HMAC extract +\nSP 800-108: $k_{param}$,\n$k_{sbox}$, $k_{perm}$, $k_{mac}$, $k_{chaos}$", fs=5.8, **ks)
    arrow(ax, 4.87, 9.0, 4.87, 8.65); arrow(ax, 6.82, 9.0, 6.82, 8.75); arrow(ax, 5.75, 8.32, 5.95, 8.32)
    box(ax, 4.0, 6.85, 3.7, 0.6, "candidate $i$: $(a_i,b_i)$ from HMAC$(k_{param}, i)$", fs=fs, **ks)
    arrow(ax, 6.82, 7.9, 6.82, 7.45)
    box(ax, 4.0, 5.75, 3.7, 0.75, "MACHINE LEARNING: integer screen\naccept if $\\hat\\lambda\\geq\\tau$  (else $i+1$)", fs=fs, **ml)
    arrow(ax, 5.85, 6.85, 5.85, 6.5); arrow(ax, 3.45, 2.92, 4.0, 6.1)
    box(ax, 4.0, 4.65, 3.7, 0.75, "exact integer check from 8 starts: bounded,\nno repeated state, Lyapunov > 0.1  (else $i+1$)", fs=fs, **ks)
    arrow(ax, 5.85, 5.75, 5.85, 5.4)
    box(ax, 4.0, 3.75, 3.7, 0.55, "chosen Hénon parameters $(a,b)$", fs=fs, **ks)
    arrow(ax, 5.85, 4.65, 5.85, 4.3)
    box(ax, 4.0, 2.45, 1.75, 0.9, "Logistic map\n(52-bit) → Fisher–\nYates: S-box $S$", fs=fs, **ks)
    box(ax, 5.95, 2.45, 1.75, 0.9, "SHAKE-256 sort:\npermutations\n$\\pi_1$, $\\pi_2$", fs=fs, **ks)
    box(ax, 4.0, 0.95, 3.7, 1.0, "key-setup output: $(a,b)$, $S$, $S^{-1}$, $\\pi_1$, $\\pi_2$,\n$k_{mac}$, $k_{chaos}$ (cached; reused for\nevery image under this key file)", fs=fs, **ks)
    arrow(ax, 4.87, 2.45, 4.87, 1.95); arrow(ax, 6.82, 2.45, 6.82, 1.95)
    # phase 2
    box(ax, 8.2, 9.0, 1.75, 0.65, "fresh nonce\n$\\nu$ (128 bit)", fs=fs, **io)
    box(ax, 10.1, 9.0, 1.7, 0.65, "plain image\n$I$", fs=fs, **io)
    box(ax, 8.2, 7.95, 1.75, 0.7, "$k_\\nu$ = KDF$(k_{chaos}, \\nu)$;\nlane starts", fs=fs, **en)
    arrow(ax, 9.07, 9.0, 9.07, 8.65)
    box(ax, 8.2, 6.6, 1.75, 1.0, "$3h$ Hénon lanes (1,536)\nwith $(a,b)$, 30-bit\nfixed point; lane\ncheck → masks\n$m^{(1)},\\dots,m^{(6)}$", fs=5.8, **en)
    arrow(ax, 9.07, 7.95, 9.07, 7.6)
    rounds = ["round 1: fwd + bwd two-\ntap chain ($S$, $m^{(1)}, m^{(2)}$)", "permute bytes with $\\pi_1$",
              "round 2 ($S$, $m^{(3)}, m^{(4)}$)", "permute bytes with $\\pi_2$", "round 3 ($S$, $m^{(5)}, m^{(6)}$)"]
    yy = 7.9
    for i, t in enumerate(rounds):
        h = 0.62 if i == 0 else 0.5
        box(ax, 10.1, yy - h, 1.7, h, t, fs=5.6, **en)
        if i:
            arrow(ax, 10.95, yy + 0.3, 10.95, yy)
        yy -= h + 0.3
    arrow(ax, 10.95, 9.0, 10.95, 7.9)
    arrow(ax, 9.95, 7.1, 10.1, 7.5)
    box(ax, 8.2, 2.45, 3.6, 0.75, "tag $T$ = HMAC($k_{mac}$, header $\\Vert \\nu\\Vert C$)", fs=fs, **en)
    arrow(ax, 10.95, yy + 0.3, 10.95, 3.2)
    box(ax, 8.2, 1.2, 3.6, 0.75, "output: cipher image $C$ with $\\nu$ and $T$\nin the PNG; decryption checks $T$ first", fs=fs, **io)
    arrow(ax, 10.0, 2.45, 10.0, 1.95)
    arrow(ax, 7.7, 1.45, 8.2, 6.9)
    # legend
    for k, (lab, st) in enumerate((("machine learning", ml), ("key setup", ks), ("encryption", en), ("input / output", io))):
        box(ax, 0.25 + k * 0.0, 1.55 - k * 0.38, 0.35, 0.25, "", **st)
        ax.text(0.7, 1.67 - k * 0.38, lab, fontsize=6.3, va="center")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    fig.savefig(os.path.join(FIG, "fig5_architecture.png"), dpi=250); plt.close(fig)


def fig6():
    """Adjacent-pixel scatter plots of Peppers (red channel), plain and cipher, horizontal/vertical/diagonal."""
    from common2 import corr_all_pairs
    n = "Pepper"
    img = load(n)
    n0 = nonce_for(n, 0)
    enc, _, tag = H.encrypt(img, MASTER, kpw(), nonce=n0)
    assert np.array_equal(H.decrypt(enc, MASTER, kpw(), n0, tag), img)
    rng = np.random.default_rng(2026)
    hh, ww = img.shape[:2]
    rr = rng.integers(0, hh - 1, 3000); cc = rng.integers(0, ww - 1, 3000)
    dirs = (("horizontal", 0, 1), ("vertical", 1, 0), ("diagonal", 1, 1))
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.6))
    letters = iter("abcdef")
    for row, (im, lab) in enumerate(((img, "plain"), (enc, "cipher"))):
        ch = im[:, :, 0].astype(int)
        rs = corr_all_pairs(im[:, :, 0])
        for k, (dname, dr, dc) in enumerate(dirs):
            ax = axs[row, k]
            ax.scatter(ch[rr, cc], ch[rr + dr, cc + dc], s=1.2, c="#2a5d9f" if row == 0 else "#b2182b", lw=0)
            ax.set_xlim(0, 255); ax.set_ylim(0, 255); ax.set_aspect("equal")
            ax.set_xticks([0, 128, 255]); ax.set_yticks([0, 128, 255]); ax.tick_params(labelsize=6, length=2)
            ax.set_title(f"({next(letters)}) {lab}, {dname}, ρ = {rs[k]:.4f}", fontsize=7)
            ax.set_xlabel("pixel value at (i, j)", fontsize=6)
            if k == 0:
                ax.set_ylabel("value of adjacent pixel", fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_corr.png"), dpi=220); plt.close(fig)


if __name__ == "__main__":
    for w in (sys.argv[1:] or ["1", "2", "3", "4", "5", "6"]):
        globals()["fig" + w](); print("fig", w)
