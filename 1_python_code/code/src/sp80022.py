"""NIST SP 800-22 Rev. 1a statistical tests (Rukhin et al., 2010), parameters as in Section 2 of the
specification. Each test returns a list of p-values (several for the multi-statistic tests)."""
import math

import numpy as np
from scipy.special import erfc, gammaincc
from scipy.stats import norm


def frequency(e):
    n = e.size
    s = np.sum(2 * e.astype(np.int64) - 1)
    return [float(erfc(abs(s) / math.sqrt(2 * n)))]


def block_frequency(e, M=128):
    N = e.size // M
    pi = e[:N * M].reshape(N, M).mean(axis=1)
    chi2 = 4 * M * np.sum((pi - 0.5) ** 2)
    return [float(gammaincc(N / 2, chi2 / 2))]


def cumulative_sums(e):
    n = e.size
    x = 2 * e.astype(np.int64) - 1
    out = []
    for seq in (x, x[::-1]):
        z = np.max(np.abs(np.cumsum(seq)))
        s1 = sum(norm.cdf((4 * k + 1) * z / math.sqrt(n)) - norm.cdf((4 * k - 1) * z / math.sqrt(n))
                 for k in range(int(math.floor((-n / z + 1) / 4)), int(math.floor((n / z - 1) / 4)) + 1))
        s2 = sum(norm.cdf((4 * k + 3) * z / math.sqrt(n)) - norm.cdf((4 * k + 1) * z / math.sqrt(n))
                 for k in range(int(math.floor((-n / z - 3) / 4)), int(math.floor((n / z - 1) / 4)) + 1))
        out.append(float(1 - s1 + s2))
    return out


def runs(e):
    n = e.size
    pi = e.mean()
    if abs(pi - 0.5) >= 2 / math.sqrt(n):
        return [0.0]
    v = 1 + np.count_nonzero(e[1:] != e[:-1])
    return [float(erfc(abs(v - 2 * n * pi * (1 - pi)) / (2 * math.sqrt(2 * n) * pi * (1 - pi))))]


def longest_run(e, M=10000):
    N = e.size // M
    probs = [0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727]
    counts = np.zeros(7)
    for blk in e[:N * M].reshape(N, M):
        d = np.diff(np.concatenate(([0], blk, [0])))
        longest = int(np.max(np.flatnonzero(d == -1) - np.flatnonzero(d == 1))) if blk.any() else 0
        counts[min(max(longest, 10), 16) - 10] += 1
    chi2 = np.sum((counts - N * np.array(probs)) ** 2 / (N * np.array(probs)))
    return [float(gammaincc(3, chi2 / 2))]


def _gf2_rank(rows):
    rank = 0
    rows = list(rows)
    for bit in reversed(range(32)):
        piv = next((i for i in range(rank, len(rows)) if rows[i] >> bit & 1), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        for i in range(len(rows)):
            if i != rank and rows[i] >> bit & 1:
                rows[i] ^= rows[rank]
        rank += 1
    return rank


def binary_matrix_rank(e):
    N = e.size // 1024
    f = [0, 0, 0]
    for blk in e[:N * 1024].reshape(N, 32, 32):
        rows = [int("".join(map(str, r)), 2) for r in blk]
        rk = _gf2_rank(rows)
        f[0 if rk == 32 else 1 if rk == 31 else 2] += 1
    p = [0.2887880951538411, 0.5775761901732046, 0.13363571467295432]   # exact values for 32 x 32
    chi2 = sum((f[i] - p[i] * N) ** 2 / (p[i] * N) for i in range(3))
    return [float(math.exp(-chi2 / 2))]


def dft(e):
    n = e.size
    m = np.abs(np.fft.fft(2.0 * e - 1))[: n // 2]
    t = math.sqrt(math.log(1 / 0.05) * n)
    n0, n1 = 0.95 * n / 2, np.count_nonzero(m < t)
    d = (n1 - n0) / math.sqrt(n * 0.95 * 0.05 / 4)
    return [float(erfc(abs(d) / math.sqrt(2)))]


def _aperiodic_templates(m):
    out = []
    for v in range(1 << m):
        b = format(v, f"0{m}b")
        if all(b[:m - s] != b[s:] for s in range(1, m)):
            out.append(b)
    return out


def non_overlapping_template(e, m=9, N=8):
    n = e.size
    M = n // N
    mu = (M - m + 1) / 2 ** m
    var = M * (1 / 2 ** m - (2 * m - 1) / 2 ** (2 * m))
    s = "".join(map(str, e[:N * M].tolist()))
    blocks = [s[i * M:(i + 1) * M] for i in range(N)]
    ps = []
    for tpl in _aperiodic_templates(m):
        w = np.array([b.count(tpl) for b in blocks])   # str.count is non-overlapping, as required
        chi2 = np.sum((w - mu) ** 2 / var)
        ps.append(float(gammaincc(N / 2, chi2 / 2)))
    return ps


def overlapping_template(e, m=9, M=1032):
    N = e.size // M
    pi = [0.364091, 0.185659, 0.139381, 0.100571, 0.070432, 0.139865]
    v = np.zeros(6)
    for blk in e[:N * M].reshape(N, M):
        c = np.convolve(blk, np.ones(m, int), mode="valid")
        v[min(int(np.count_nonzero(c == m)), 5)] += 1
    chi2 = np.sum((v - N * np.array(pi)) ** 2 / (N * np.array(pi)))
    return [float(gammaincc(5 / 2, chi2 / 2))]


def universal(e, L=7, Q=1280):
    n = e.size
    K = n // L - Q
    blocks = e[: (Q + K) * L].reshape(Q + K, L) @ (1 << np.arange(L - 1, -1, -1))
    last = np.zeros(1 << L, dtype=np.int64)
    for i in range(Q):
        last[blocks[i]] = i + 1
    total = 0.0
    for i in range(Q, Q + K):
        total += math.log2(i + 1 - last[blocks[i]])
        last[blocks[i]] = i + 1
    fn = total / K
    expected, variance = 6.1962507, 3.125
    c = 0.7 - 0.8 / L + (4 + 32 / L) * K ** (-3 / L) / 15
    sigma = c * math.sqrt(variance / K)
    return [float(erfc(abs(fn - expected) / (math.sqrt(2) * sigma)))]


def linear_complexity(e, M=500):
    N = e.size // M
    mu = M / 2 + (9 + (-1) ** (M + 1)) / 36 - (M / 3 + 2 / 9) / 2 ** M
    pi = [0.010417, 0.03125, 0.125, 0.5, 0.25, 0.0625, 0.020833]
    v = np.zeros(7)
    for blk in e[:N * M].reshape(N, M):
        L = _bm_fast(blk)
        t = (-1) ** M * (L - mu) + 2 / 9
        idx = 0 if t <= -2.5 else 1 if t <= -1.5 else 2 if t <= -0.5 else 3 if t <= 0.5 else 4 if t <= 1.5 else 5 if t <= 2.5 else 6
        v[idx] += 1
    chi2 = np.sum((v - N * np.array(pi)) ** 2 / (N * np.array(pi)))
    return [float(gammaincc(3, chi2 / 2))]


def _bm_fast(blk):
    """Berlekamp–Massey over GF(2) with Python-int bit vectors (bit j of c is c_j)."""
    s = [int(x) for x in blk]
    n = len(s)
    c, b = 1, 1
    L, m = 0, 1
    seq = 0          # bit j holds s[i-j] after update: maintained as reversed window
    for i in range(n):
        seq = ((seq << 1) | s[i]) & ((1 << (n + 1)) - 1)
        d = bin(c & seq & ((1 << (L + 1)) - 1)).count("1") & 1
        if d == 0:
            m += 1
        elif 2 * L <= i:
            t = c
            c ^= b << m
            L, b, m = i + 1 - L, t, 1
        else:
            c ^= b << m
            m += 1
    return L


def _psi2(e, m):
    if m <= 0:
        return 0.0
    n = e.size
    ext = np.concatenate((e, e[: m - 1])).astype(np.int64)
    idx = np.zeros(n, dtype=np.int64)
    for j in range(m):
        idx = (idx << 1) | ext[j:j + n]
    counts = np.bincount(idx, minlength=1 << m)
    return float((1 << m) / n * np.sum(counts.astype(np.float64) ** 2) - n)


def serial(e, m=16):
    p0, p1, p2 = _psi2(e, m), _psi2(e, m - 1), _psi2(e, m - 2)
    d1, d2 = p0 - p1, p0 - 2 * p1 + p2
    return [float(gammaincc(2 ** (m - 2), d1 / 2)), float(gammaincc(2 ** (m - 3), d2 / 2))]


def approximate_entropy(e, m=10):
    n = e.size

    def phi(mm):
        ext = np.concatenate((e, e[: mm - 1])).astype(np.int64)
        idx = np.zeros(n, dtype=np.int64)
        for j in range(mm):
            idx = (idx << 1) | ext[j:j + n]
        c = np.bincount(idx, minlength=1 << mm) / n
        c = c[c > 0]
        return float(np.sum(c * np.log(c)))

    apen = phi(m) - phi(m + 1)
    chi2 = 2 * n * (math.log(2) - apen)
    return [float(gammaincc(2 ** (m - 1), chi2 / 2))]


def _cycles(e):
    s = np.concatenate(([0], np.cumsum(2 * e.astype(np.int64) - 1), [0]))
    zeros = np.flatnonzero(s == 0)
    return s, zeros


def random_excursions(e):
    s, zeros = _cycles(e)
    J = len(zeros) - 1
    if J < 500:
        return None
    states = [-4, -3, -2, -1, 1, 2, 3, 4]
    v = {x: np.zeros(6) for x in states}
    for a, b in zip(zeros[:-1], zeros[1:]):
        seg = s[a:b + 1]
        for x in states:
            v[x][min(int(np.count_nonzero(seg == x)), 5)] += 1
    out = []
    for x in states:
        ax = abs(x)
        pi = [1 - 1 / (2 * ax)] + [1 / (4 * x * x) * (1 - 1 / (2 * ax)) ** (k - 1) for k in range(1, 5)] \
            + [1 / (2 * ax) * (1 - 1 / (2 * ax)) ** 4]
        pi = np.array(pi)
        chi2 = np.sum((v[x] - J * pi) ** 2 / (J * pi))
        out.append(float(gammaincc(5 / 2, chi2 / 2)))
    return out


def random_excursions_variant(e):
    s, zeros = _cycles(e)
    J = len(zeros) - 1
    if J < 500:
        return None
    out = []
    for x in list(range(-9, 0)) + list(range(1, 10)):
        xi = np.count_nonzero(s == x)
        out.append(float(erfc(abs(xi - J) / math.sqrt(2 * J * (4 * abs(x) - 2)))))
    return out


TESTS = [("Frequency (monobit)", frequency), ("Block frequency", block_frequency),
         ("Cumulative sums", cumulative_sums), ("Runs", runs), ("Longest run of ones", longest_run),
         ("Binary matrix rank", binary_matrix_rank), ("DFT (spectral)", dft),
         ("Non-overlapping template", non_overlapping_template), ("Overlapping template", overlapping_template),
         ("Maurer's universal", universal), ("Approximate entropy", approximate_entropy),
         ("Random excursions", random_excursions), ("Random excursions variant", random_excursions_variant),
         ("Serial", serial), ("Linear complexity", linear_complexity)]


def run_all(e):
    return {name: f(e) for name, f in TESTS}
