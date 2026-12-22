"""Collect every number quoted in the paper into results/values.json and write the tables as Markdown
(results/tables/*.md). The paper template refers to these by name, so text and results cannot drift apart."""
import json, math, os
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest, fisher_exact
from common2 import CRIT, LABEL, NAMES, RES

V, T = {}, {}
TD = os.path.join(RES, "tables"); os.makedirs(TD, exist_ok=True)


def f(x, d=4):
    return f"{x:.{d}f}"


def load(n):
    p = os.path.join(RES, n)
    return json.load(open(p)) if os.path.exists(p) else None


def table(name, header, rows, align=None, widths=None):
    """widths: relative column widths (pandoc reads them from the number of dashes)."""
    align = align or ["l"] + ["r"] * (len(header) - 1)
    widths = widths or [10] * len(header)
    sep = ["-" * w if a == "l" else "-" * (w - 1) + ":" for a, w in zip(align, widths)]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(sep) + "|"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    T[name] = "\n".join(lines)


# ---------------- main security analysis ----------------
M = load("main.json")
V["n_img"] = len(NAMES)
V["npcr_crit"] = f(CRIT["npcr_crit"]); V["uaci_lo"] = f(CRIT["uaci_lo"]); V["uaci_hi"] = f(CRIT["uaci_hi"])
V["chi2_crit"] = f(M["chi2_crit"], 2)
V["lent_lo"], V["lent_hi"] = f(M["localcrit"]["lo"]), f(M["localcrit"]["hi"])
S = [s for s in M["stats"] if s["scheme"] == "hlc_h2"]
A = [s for s in M["stats"] if s["scheme"] == "aes_gcm"]
V["main_lossless"] = sum(s["lossless"] for s in S)
rows = []
for s in S:
    st = s["strict"]
    rows.append([LABEL[s["image"]], f(min(s["entropy"])), f(np.mean(s["local_entropy"])), f(max(s["chi2"]), 1),
                 f(s["max_abs_corr"]), f(np.mean([x["npcr"] for x in st])), f(np.mean([x["uaci"] for x in st])),
                 f"{sum(x['npcr_pass'] for x in st)}/{sum(x['uaci_pass'] for x in st)}"])
st = [x for s in A for x in s["normal"]]
rows.append(["AES-256-GCM (12 images)", f(min(min(s["entropy"]) for s in A)), f(np.mean([np.mean(s["local_entropy"]) for s in A])),
             f(max(max(s["chi2"]) for s in A), 1), f(max(s["max_abs_corr"] for s in A)),
             f(np.mean([x["npcr"] for x in st])), f(np.mean([x["uaci"] for x in st])),
             f"{sum(x['npcr_pass'] for x in st)}/{sum(x['uaci_pass'] for x in st)} (of {len(st)})"])
table("t_sec", ["Image", "Entropy (min)", "Local entropy", "χ² (max)", "max abs ρ", "NPCR %", "UACI %", "Passes NPCR/UACI (of 10)"], rows,
      widths=[22, 10, 10, 9, 9, 10, 10, 11])
for k in ("strict", "normal", "repeat"):
    v = [x for s in S for x in s[k]]
    V[f"main_{k}_npcr_pass"] = sum(x["npcr_pass"] for x in v); V[f"main_{k}_uaci_pass"] = sum(x["uaci_pass"] for x in v)
    V[f"main_{k}_n"] = len(v)
    V[f"main_{k}_npcr_mean"] = f(np.mean([x["npcr"] for x in v])); V[f"main_{k}_uaci_mean"] = f(np.mean([x["uaci"] for x in v]))
    V[f"main_{k}_p"] = f(binomtest(V[f"main_{k}_npcr_pass"], len(v), 0.95).pvalue, 2)
for k in ("normal", "repeat"):
    v = [x for s in A for x in s[k]]
    V[f"aes_{k}_npcr_pass"] = sum(x["npcr_pass"] for x in v); V[f"aes_{k}_uaci_pass"] = sum(x["uaci_pass"] for x in v)
V["main_chi2_pass"] = sum(c <= M["chi2_crit"] for s in S for c in s["chi2"]); V["main_chi2_n"] = 3 * len(S)
V["aes_chi2_pass"] = sum(c <= M["chi2_crit"] for s in A for c in s["chi2"])
V["main_lent_pass"] = sum(M["localcrit"]["lo"] <= x <= M["localcrit"]["hi"] for s in S for x in s["local_entropy"])
V["aes_lent_pass"] = sum(M["localcrit"]["lo"] <= x <= M["localcrit"]["hi"] for s in A for x in s["local_entropy"])
V["main_entropy_min"] = f(min(min(s["entropy"]) for s in S)); V["main_maxr"] = f(max(s["max_abs_corr"] for s in S))
V["plain_corr_h_mean"] = f(np.mean([s["corr_plain"][0] for s in S]))
V["cipher_corr_h_absmean"] = f(np.mean([abs(s["corr"][0]) for s in S]))
# Comparison with two recent published schemes. HLC-H2 values come from results/main.json (strict NPCR/UACI,
# mean of 10 one-bit changes; correlation and entropy are means over the three channels). The published values are
# copied from the papers: CHM-IEA, Lu et al., J King Saud Univ Comput Inf Sci 37:254 (2025), Tables 1-2;
# ECPD-MIE, Mishra et al., PLoS One 21(9):e0357571 (2026), Tables 7, 13 and Section "Information entropy analysis"
# (average over its eight test images, six grey-scale and two colour; entropy for its 512x512 images).
rows = []
for n, lab in (("baboon", "Baboon"), ("Pepper", "Peppers")):
    s_ = next(x for x in S if x["image"] == n)
    rows.append([f"HLC-H2 (this work), {lab}", *[f(c).replace("-0.0000", "0.0000") for c in s_["corr"]], f(np.mean(s_["entropy"])),
                 f(np.mean([x["npcr"] for x in s_["strict"]])), f(np.mean([x["uaci"] for x in s_["strict"]])), "Yes"])
    V[f"cmp_{n}_npcr"] = rows[-1][5]; V[f"cmp_{n}_uaci"] = rows[-1][6]
rows += [["CHM-IEA [@lu25], Baboon", "0.0012", "0.0010", "0.0030", "7.99956", "99.609463", "33.461080", "No"],
         ["CHM-IEA [@lu25], Peppers", "0.0040", "0.0062", "0.0074", "7.99917", "99.609487", "33.430770", "No"],
         ["ECPD-MIE [@mishra26], average of 8 images", "0.0033", "-0.0028", "0.0022", "7.9993", "99.6155", "33.4730", "No"]]
table("t_cmp", ["Scheme and image", "ρ (H)", "ρ (V)", "ρ (D)", "Entropy", "NPCR %", "UACI %", "Tag"], rows,
      widths=[30, 9, 9, 9, 9, 11, 11, 7])
ks = defaultdict(list)
for k in M["keysens"]:
    ks[k["component"]].append(k)
rows = []
for c, v in ks.items():
    rows.append([c, f(np.mean([x["npcr"] for x in v])), f(np.mean([x["uaci"] for x in v])),
                 f"{sum(x['npcr_pass'] for x in v)}/{len(v)}", f"{sum(x['uaci_pass'] for x in v)}/{len(v)}", f"{sum(x['tag_rejected'] for x in v)}/{len(v)}",
                 f(np.mean([x["wrong_dec_npcr"] for x in v]), 2), f(np.mean([x["wrong_dec_psnr"] for x in v]), 2)])
table("t_keysens", ["Change", "NPCR %", "UACI %", "NPCR pass", "UACI pass", "Tag rejects", "Bytes wrong % (without tag check)", "PSNR dB (without tag check)"], rows,
      widths=[22, 10, 10, 8, 8, 8, 13, 13])
for lab in ("black", "white"):
    sp = M["special"][lab]
    V[f"{lab}_entmin"] = f(min(sp["entropy"])); V[f"{lab}_chi2max"] = f(max(sp["chi2"]), 1); V[f"{lab}_maxr"] = f(sp["max_abs_corr"])
rb = defaultdict(list)
for k in M["robust"]:
    rb[k["attack"]].append(k)
rows = [[a, f"{sum(x['accepted'] for x in v)}/{len(v)}", f(np.mean([x['psnr_no_tag'] for x in v]), 2),
         f(np.mean([x['pixels_wrong_pct'] for x in v]), 1)] for a, v in rb.items()]
table("t_robust", ["Change to the cipher image", "Accepted with tag check", "PSNR without tag check (dB)", "Pixels wrong %"], rows,
      widths=[30, 18, 18, 14])
tm = M["timing"]; B = None
V.update(t_pw_ms=f(tm["password_kdf"] * 1000, 0), t_setup_ms=f(tm["key_setup_total"] * 1000, 0), t_enc_ms=f(tm["encrypt"] * 1000, 0),
         t_dec_ms=f(tm["decrypt"] * 1000, 0), t_ks_ms=f(tm["keystream_only"] * 1000, 0), t_aes_ms=f(tm["aes_gcm_encrypt"] * 1000, 2),
         t_aes_ratio=f(tm["encrypt"] / tm["aes_gcm_encrypt"], 0))
if B:
    bt = B["timing"]
    V.update(old_keygen_ms=f(bt["key_generation_with_ga"] * 1000, 0), old_enc_ms=f(bt["encrypt"] * 1000, 0),
             old_dec_ms=f(bt["decrypt"] * 1000, 0), old_per_image_ms=f((bt["key_generation_with_ga"] + bt["encrypt"]) * 1000, 0),
             speedup_enc=f(bt["encrypt"] / tm["encrypt"], 1), speedup_dec=f(bt["decrypt"] / tm["decrypt"], 1),
             speedup_image=f((bt["key_generation_with_ga"] + bt["encrypt"]) / tm["encrypt"], 1))
    bg = defaultdict(list)
    for x in B["generic"]:
        bg[x["variant"]].append(x)
    for v, L in bg.items():
        stt = [s for x in L for s in x["strict"]]
        V[f"old_{v}_strict"] = f"{sum(s['npcr_pass'] for s in stt)}/{len(stt)}"
        V[f"old_{v}_strict_u"] = f"{sum(s['uaci_pass'] for s in stt)}/{len(stt)}"
        V[f"old_{v}_repeat_id"] = f"{sum(x['repeat']['identical'] for x in L)}/{len(L)}"
        V[f"old_{v}_linear"] = f(np.mean([x['linear'] for x in L]), 2)
        V[f"old_{v}_lossless"] = sum(x["lossless"] for x in L)

# ---------------- ablation ----------------
R = load("ablation.json")
g = defaultdict(list)
for x in R["generic"]:
    g[x["variant"]].append(x)
NAMEV = {"full": "HLC-H2 (all stages)", "pwd_sha256": "SHA-256 instead of scrypt", "kdf_split": "Key split into parts (no KDF)",
         "no_screen": "No learned screen", "no_verify": "No exact orbit check", "no_screen_verify": "Neither screen nor check",
         "float": "Floating point instead of fixed point", "zero_keystream": "Zero keystream", "fixed_nonce": "Fixed nonce",
         "aes_keystream": "AES-256-CTR keystream (control)", "sbox_identity": "Identity S-box", "no_perm": "No permutation",
         "xor_chain": "XOR chaining", "single_tap": "Single-tap chaining", "fwd_only": "Forward pass only",
         "rounds1": "One round", "rounds2": "Two rounds", "no_mac": "No authentication tag"}
SC = load("screen.json")
meet = {v: [m for m in R["meet"] if m["variant"] == v] for v in ("full", "single_tap")}
for v, L in meet.items():
    e = sum(m["eq_end"] for m in L); n = sum(m["n_end"] for m in L)
    V[f"meet_{v}_ratio"] = f(e / n * 256, 2); V[f"meet_{v}_p"] = f"{binomtest(e, n, 1 / 256).pvalue:.1e}"
    V[f"meet_{v}_npcr"] = f"{sum(m['npcr_pass'] for m in L)}/{sum(m['pairs'] for m in L)}"
kb = {v: [b for x in R["keybit"] if x["variant"] == v for b in x["bits"]] for v in ("full", "kdf_split")}
for v, L in kb.items():
    V[f"kb_{v}_identical"] = f"{sum(b['identical'] for b in L)}/{len(L)}"; V[f"kb_{v}_npcr"] = f"{sum(b['npcr_pass'] for b in L)}/{len(L)}"
tp = {v: [t for t in R["tamper"] if t["variant"] == v] for v in ("full", "no_mac")}
for v, L in tp.items():
    V[f"tamper_{v}"] = f"{sum(t['tampered']['rejected'] for t in L)}/{len(L)}"
    V[f"wrongpw_{v}"] = f"{sum(t['wrong_password']['rejected'] for t in L)}/{len(L)}"
V["guess_scrypt_ms"] = f(R["guess"]["scrypt"] * 1000, 0); V["guess_sha_us"] = f(R["guess"]["sha256"] * 1e6, 2)
V["guess_ratio"] = f"{R['guess']['scrypt'] / R['guess']['sha256']:,.0f}"
cf = R["cross"]["float"]
V["cross_float_ok"] = f"{sum(c['lossless'] for c in cf)}/{len(cf)}"; V["cross_float_ksdiff"] = f(np.mean([c["keystream_bytes_differ_pct"] for c in cf]), 1)
V["cross_float_wrong"] = f(np.mean([c["wrong_pct"] for c in cf]), 1)
V["cross_fixed_ok"] = f"{sum(c['python_int_equals_numpy'] for c in R['cross']['fixed'])}/{len(R['cross']['fixed'])}"
ss = SC["summary"] if SC else {}
SPEC = {"full": "all stage tests passed",
        "pwd_sha256": f"{V['guess_sha_us']} µs per guess (scrypt {V['guess_scrypt_ms']} ms)",
        "kdf_split": f"{V['kb_kdf_split_identical']} key-bit changes leave the image unchanged (full: {V['kb_full_identical']})",
        "no_screen": (f"{ss['verify only']['weak']}/1000 weak keys (with screen: {ss['screen+verify']['weak']})" if ss else ""),
        "no_verify": (f"{ss['screen only']['weak']}/1000 weak keys" if ss else ""),
        "no_screen_verify": (f"{ss['neither']['weak']}/1000 weak keys" if ss else ""),
        "float": f"second implementation decrypts {V['cross_float_ok']} images (fixed point: {V['cross_fixed_ok']} equal)",
        "zero_keystream": "same image gives the same cipher image", "fixed_nonce": "same image gives the same cipher image",
        "aes_keystream": "none (control)", "sbox_identity": "cipher is linear mod 256",
        "no_perm": "change stays in one row and channel", "xor_chain": "differences cancel",
        "single_tap": f"meeting bytes unchanged {V['meet_single_tap_ratio']}× too often",
        "fwd_only": "bytes before the change unaffected", "rounds1": "change stays in one lane", "rounds2": "change reaches {} % of bytes".format(f(np.mean([s["npcr"] for x in g["rounds2"] for s in x["strict"]]), 2)),
        "rounds1_": "",
        "no_mac": f"modified images accepted: {12 - int(V['tamper_no_mac'].split('/')[0])}/12"}
rows = []
for v, L in g.items():
    stt = [s for x in L for s in x["strict"]]
    rows.append([NAMEV[v], f"{sum(x['lossless'] for x in L)}/12", f"{sum(s['npcr_pass'] for s in stt)}/{len(stt)}",
                 f"{sum(s['uaci_pass'] for s in stt)}/{len(stt)}", f"{sum(x['repeat']['identical'] for x in L)}/12",
                 f(np.mean([x['linear'] for x in L]), 2), SPEC[v]])
    V[f"abl_{v}_strict"] = f"{sum(s['npcr_pass'] for s in stt)}/{len(stt)}"
    V[f"abl_{v}_linear"] = f(np.mean([x['linear'] for x in L]), 2)
    V[f"abl_{v}_repeat_id"] = f"{sum(x['repeat']['identical'] for x in L)}/12"
    V[f"abl_{v}_npcr_mean"] = f(np.mean([s['npcr'] for s in stt]), 2)
table("t_abl", ["Variant", "Exact", "Strict NPCR", "Strict UACI", "Repeat same", "Linear %",
                "Stage-specific test"], rows, ["l", "r", "r", "r", "r", "r", "l"], [24, 8, 9, 9, 9, 9, 33])
V["abl_entropy_min"] = f(min(x["entropy_min"] for x in R["generic"]))
V["abl_maxr_max"] = f(max(x["max_abs_corr"] for x in R["generic"]))

# ---------------- screen ----------------
if SC:
    t = SC["testset"]; fsc = SC["screen_file"]
    V.update(scr_train_r2=f(fsc["train_r2"], 3), scr_threshold=f(fsc["threshold"] / 2 ** 24, 3), scr_val_prec=f(fsc["val_precision"], 3),
             scr_val_recall=f(fsc["val_recall"], 3), scr_test_pass=f(t["exact_pass"], 3), scr_test_accept=f(t["accept"], 3),
             scr_test_prec=f(t["precision"], 3), scr_test_recall=f(t["recall"], 3), scr_lam_acc=f(t["lyap_mean_accepted"], 3),
             scr_lam_pass=f(t["lyap_mean_exact_pass"], 3), scr_lam_all=f(t["lyap_mean_all"], 3),
             scr_nonchaotic_pct=f((1 - t["exact_pass"]) * 100, 1), scr_test_pass_pct=f(t["exact_pass"] * 100, 1),
             scr_test_accept_pct=f(t["accept"] * 100, 1), scr_test_prec_pct=f(t["precision"] * 100, 1),
             scr_test_recall_pct=f(t["recall"] * 100, 1))
    rows = []
    for k in ("screen+verify", "verify only", "screen only", "neither"):
        s = ss[k]
        tk = np.array([x[k]["time"] for x in SC["keys"]]) * 1000
        kk = k.replace('+', '_').replace(' ', '_')
        V[f"scr_{kk}_time_mean"] = f(tk.mean(), 1); V[f"scr_{kk}_time_p95"] = f(np.percentile(tk, 95), 1)
        V[f"scr_{kk}_multi"] = int(sum(x[k]["verifications"] > 1 for x in SC["keys"]))
        rows.append([{"screen+verify": "screen + exact check (HLC-H2)", "verify only": "exact check only", "screen only": "screen only",
                      "neither": "neither"}[k], f"{s['weak']}/{s['keys']}", f(s["verifications_mean"], 2), f"{f(s['time_median_ms'], 1)} / {f(tk.mean(), 1)} / {f(np.percentile(tk, 95), 1)}", f(s["lyap_mean"], 3),
                     f(s["lane_entropy_ok"], 3), (f(s["lane_entropy_weak"], 2) if s["lane_entropy_weak"] is not None else "–")])
        V[f"scr_{k.replace('+', '_').replace(' ', '_')}_weak"] = s["weak"]
        V[f"scr_{k.replace('+', '_').replace(' ', '_')}_lam"] = f(s["lyap_mean"], 3)
        V[f"scr_{k.replace('+', '_').replace(' ', '_')}_time"] = f(s["time_median_ms"], 1)
        V[f"scr_{k.replace('+', '_').replace(' ', '_')}_ver"] = f(s["verifications_mean"], 2)
        V[f"scr_{k.replace('+', '_').replace(' ', '_')}_lane_entropy_weak"] = f(s["lane_entropy_weak"], 2) if s["lane_entropy_weak"] is not None else "–"
    table("t_screen", ["Parameter selection", "Weak keys", "Exact checks per key", "Time per key, median / mean / 95th pct. (ms)", "Mean λ of chosen (a, b)",
                       "Lane entropy, sound keys (bits)", "Lane entropy, weak keys (bits)"], rows, widths=[18, 9, 9, 16, 10, 11, 11])
    # one-sided exact binomial test of 0 weak keys in 1,000 against the check-only rate, and Fisher's exact test
    # (two-sided) of 0/1,000 against the observed 19/1,000
    V["scr_p_weak"] = f"{binomtest(0, 1000, ss['verify only']['weak'] / 1000, alternative='less').pvalue:.2e}"
    vw = ss['verify only']['weak']
    V["scr_p_fisher"] = f"{fisher_exact([[0, 1000], [vw, 1000 - vw]]).pvalue:.2e}"

# ---------------- NIST ----------------
for nm in ("ks_hlc_h2", "ks_aes_ctr", "img_hlc_h2"):
    r = load(os.path.join("nist", nm + ".json"))
    if r:
        tests = [t for t in r["tests"] if t.get("statistics")]
        V[f"nist_{nm}_pass"] = sum(t["verdict"] == "pass" for t in tests); V[f"nist_{nm}_n"] = len(tests)
        V[f"nist_{nm}_seq"] = r["sequences"]
        V[f"nist_{nm}_fail"] = ", ".join(t["test"] for t in tests if t["verdict"] != "pass") or "none"
        V[f"nist_{nm}_minprop"] = f(min(t["prop_min_over_stats"] for t in tests), 3)

# ---------------- neural distinguishers ----------------
ND = {}
for s, names in (("A", ["hlc_h2", "aes_ctr"]), ("B", ["hlc_h2", "aes_ctr", "urandom"]),
                 ("C", ["hlc_h2", "aes_ctr", "single_tap", "fwd_only", "rounds2", "no_perm", "sbox_identity", "xor_chain", "aes_ctr_reused"])):
    for n in names:
        r = load(os.path.join("nd", f"{s}_{n}.json"))
        if r:
            ND[(s, n)] = r
NDN = {"hlc_h2": "HLC-H2", "aes_ctr": "AES-256-CTR, fresh key", "urandom": "os.urandom", "single_tap": "single-tap chaining",
       "fwd_only": "forward pass only", "rounds2": "two rounds", "no_perm": "no permutation", "sbox_identity": "identity S-box",
       "xor_chain": "XOR chaining", "aes_ctr_reused": "AES-256-CTR, key and nonce reused"}
alpha = 0.01 / max(1, len(ND))
rows = []
for (s, n), r in ND.items():
    det = "yes" if r["p"] < alpha else "no"
    rows.append([s, NDN[n], f"{r['acc'] * 100:.2f}", f"[{r['ci'][0] * 100:.2f}, {r['ci'][1] * 100:.2f}]",
                 (f"{r['p']:.1e}" if r["p"] >= 1e-300 else "<1e-300"), f(r["auc"], 3), f"{r['group_correct']}/{r['groups']}", det])
    V[f"nd_{s}_{n}_acc"] = f"{r['acc'] * 100:.2f}"; V[f"nd_{s}_{n}_p"] = f"{r['p']:.2f}" if r["p"] > 0.01 else f"{r['p']:.1e}"
    V[f"nd_{s}_{n}_groups"] = f"{r['group_correct']}/{r['groups']}"
V["nd_jobs"] = len(ND); V["nd_alpha"] = f"{alpha:.1e}"
if ND:
    table("t_nd", ["Set", "Cipher or generator", "Acc. %", "Wilson 95% CI", "p", "AUC", "Right", "Found"],
          rows, ["l", "l", "r", "r", "r", "r", "r", "l"], [6, 30, 9, 17, 10, 8, 10, 8])

json.dump(V, open(os.path.join(RES, "values.json"), "w"), indent=1, sort_keys=True)
for k, v in T.items():
    open(os.path.join(TD, k + ".md"), "w").write(v + "\n")
print(len(V), "values;", len(T), "tables")
