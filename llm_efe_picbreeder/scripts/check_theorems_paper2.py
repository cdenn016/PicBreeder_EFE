"""Numerical checks of the theorems and propositions of Paper 2 as they are now stated.

Self-contained: numpy only, float64, fixed seeds, at most 4 BLAS threads, well under a minute.
Each block prints the quantity that the statement bounds or fixes, and the script writes all of them as
JSON. They are the numbers of the appendix table of numerical checks.

Usage::

    python llm_efe_picbreeder/scripts/check_theorems_paper2.py [OUT.json]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "4"
import json
import math
import sys
import time

import numpy as np

T0 = time.time()
LS = np.array([0.4148511971788065, 0.8512041063983822, 1.4517388218015137])  # stored bandwidths (Track 2A)
KBAR = float(np.mean(LS**-2.0))
S0 = 0.05  # sigma_0^2
LAM = 1.0  # prior precision
OUT: dict[str, object] = {"kappa_bar": KBAR}


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def kern(a: np.ndarray, b: np.ndarray, ls: np.ndarray = LS) -> np.ndarray:
    d2 = np.clip(2.0 - 2.0 * a @ b.T, 0.0, None)
    return np.mean([np.exp(-d2 / (2.0 * l * l)) for l in ls], axis=0)


class RFF:
    r"""psi(z) = |L|^{-1/2} (2/p_l)^{1/2} cos(Omega_l z + b_l), concatenated over the bandwidths."""

    def __init__(self, d: int, p: int, ls: np.ndarray, rng: np.random.Generator) -> None:
        cnt = [p // len(ls) + (1 if i < p % len(ls) else 0) for i in range(len(ls))]
        self.om = np.concatenate([rng.standard_normal((c, d)) / l for c, l in zip(cnt, ls)])
        self.b = rng.uniform(0, 2 * math.pi, p)
        self.s = np.concatenate([np.full(c, math.sqrt(2.0 / c / len(ls))) for c in cnt])

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return self.s * np.cos(z @ self.om.T + self.b)


def info(var: np.ndarray | float, noise: np.ndarray | float = S0) -> np.ndarray:
    return 0.5 * np.log1p(np.asarray(var) / noise)


def erank(K: np.ndarray) -> float:
    w = np.clip(np.linalg.eigvalsh(K), 0, None)
    q = w / w.sum()
    q = q[q > 0]
    return float(np.exp(-(q * np.log(q)).sum()))


def cap(n: int, d: int, eps: float, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """n points whose smallest pairwise inner product is about 1 - eps; returns them and the measured eps."""
    c = unit(rng.standard_normal(d))
    g = unit(rng.standard_normal((n, d)))
    lo, hi = 1e-6, 10.0
    for _ in range(60):
        r = math.sqrt(lo * hi)
        z = unit(c + r * g)
        e = 1.0 - float((z @ z.T).min())
        lo, hi = (r, hi) if e < eps else (lo, r)
    return z, 1.0 - float((z @ z.T).min())


# ---------------------------------------------------------------- Theorem 1
rng = np.random.default_rng(1)
rows = []
for eps in (0.1, 0.01, 0.001):
    n = 512
    z, e = cap(n, 256, eps, rng)
    K = kern(z, z)
    dl = KBAR * e
    h2 = -dl * math.log(dl) - (1 - dl) * math.log(1 - dl)
    rows.append(dict(eps=e, lam1_over_n=float(np.linalg.eigvalsh(K)[-1] / n), lower=1 - dl, erank=erank(K), upper=math.exp(h2 + dl * math.log(n - 1))))
OUT["T1_1"] = rows
worst = 0.0
for t in range(200):
    n0 = int(rng.integers(1, 80))
    z, e = cap(n0 + 1, 64, float(10 ** rng.uniform(-4, -1)), rng)
    lam = float(10 ** rng.uniform(-1, 1))
    r = rng.uniform(0.05, 1.5, n0)
    K = kern(z, z) / lam
    v = K[-1, -1] - K[-1, :-1] @ np.linalg.solve(K[:-1, :-1] + np.diag(r), K[:-1, -1])
    worst = max(worst, float(v / (r.max() / (n0 + lam * r.max()) + 3 * KBAR * e / lam)))
OUT["T1_2_max_ratio_to_bound"] = worst

# ---------------------------------------------------------------- Theorem 2, part A
rng = np.random.default_rng(2)
psi = RFF(128, 1024, LS, rng)
P = LAM * np.eye(1024)
S = np.linalg.inv(P)
test = psi(unit(rng.standard_normal((200, 128))))
nz = rng.uniform(0.05, 1.5, 200)
mineig, maxd = np.inf, -np.inf
I_prev = info(np.einsum("ij,jk,ik->i", test, S, test), nz)
for t in range(12):
    w = psi(unit(rng.standard_normal((12, 128))))
    P = P + (w.T / rng.uniform(0.05, 1.5, 12)) @ w
    S2 = np.linalg.inv(P)
    D = S - S2
    mineig = min(mineig, float(np.linalg.eigvalsh((D + D.T) / 2)[0]))
    I = info(np.einsum("ij,jk,ik->i", test, S2, test), nz)
    maxd = max(maxd, float((I - I_prev).max()))
    S, I_prev = S2, I
OUT["T2A"] = dict(min_eig=mineig, max_change_I=maxd)

# ---------------------------------------------------------------- Theorem 2, part B
rng = np.random.default_rng(3)


def one_winner(a0: float, a1: float, c: float, tau: float, lam: float) -> tuple[float, float]:
    """epistemic variance at the old and the new feature after copies with total precision tau at the old one."""
    f = tau / (lam + tau * a0)
    return (a0 - f * a0 * a0) / lam, (a1 - f * c * c) / lam


# (i) kernel limit: every n, every pair of distinct positions
bad = 0
mn = np.inf
for _ in range(20000):
    n = int(rng.integers(1, 200))
    k = float(rng.uniform(0, 0.999))
    lam = float(10 ** rng.uniform(-1, 1))
    v0, v1 = one_winner(1.0, 1.0, k, n / S0, lam)
    bad += v1 <= v0
    mn = min(mn, v1 / v0)
v0, v1 = one_winner(1.0, 1.0, 0.0, 20 / S0, 1.0)
OUT["T2B_i_kernel"] = dict(violations=int(bad), trials=20000, min_ratio=float(mn))
# (i) finite features: sign of the change against the exact norm condition; direct matrix posterior on a subset
viol = 0
drop = 0
suff = 0
tot = 0
for m in range(40):
    f = RFF(128, 1024, LS, rng)
    z0 = unit(rng.standard_normal((250, 128)))
    ang = 10 ** rng.uniform(-4, 0.2, 250)
    z1 = unit(z0 + ang[:, None] * unit(rng.standard_normal((250, 128))))
    A, B = f(z0), f(z1)
    a0, a1, c = (A * A).sum(1), (B * B).sum(1), (A * B).sum(1)
    tau = rng.integers(1, 41, 250) / rng.uniform(S0, 1.5, 250)
    s2 = 1 - c * c / (a0 * a1)
    q0 = a0 / (LAM + tau * a0)
    q1 = (a1 - tau * c * c / (LAM + tau * a0)) / LAM
    pred = a1 * (1 + tau * a0 * s2 / LAM) > a0
    viol += int((pred != (q1 > q0)).sum())
    drop += int((q1 <= q0).sum())
    suff += int(((a1 >= a0) & (q1 <= q0)).sum())
    tot += 250
    if m == 0:
        chk = 0.0
        for i in range(5):
            Sg = np.linalg.inv(LAM * np.eye(1024) + tau[i] * np.outer(A[i], A[i]))
            chk = max(chk, abs(B[i] @ Sg @ B[i] - q1[i]))
OUT["T2B_i_features"] = dict(condition_mismatches=viol, trials=tot, drops=drop, drops_when_norm_not_smaller=suff, closed_form_err=float(chk))
# numbers of the worked example: 20 copies, noise 0.05, p = 1024, d = 128, orthogonal move
f = RFF(128, 1024, LS, np.random.default_rng(42))
z = np.eye(128)[:2]
F = f(z)
Sg = np.linalg.inv(LAM * np.eye(1024) + 20 / S0 * np.outer(F[0], F[0]))
Sg2 = np.linalg.inv(LAM * np.eye(1024) + 20 / S0 * np.outer(F[0], F[0]) + 40 / S0 * np.outer(F[1], F[1]))
k01 = float(kern(z[:1], z[1:])[0, 0])
post = np.linalg.inv(np.linalg.inv(np.array([[1, k01], [k01, 1]])) + np.diag([20 / S0, 40 / S0]))
OUT["T2B_example"] = dict(alone=[float(info(F[0] @ Sg @ F[0])), float(info(F[1] @ Sg @ F[1]))], with_other=[float(info(F[0] @ Sg2 @ F[0])), float(info(F[1] @ Sg2 @ F[1]))], kernel_with_other=[float(info(post[0, 0])), float(info(post[1, 1]))])
# (ii) two winners, kernel limit: the change has the sign of n0 - n1 for every |k| < 1
bad = 0
for _ in range(20000):
    k = float(rng.uniform(0, 0.99))
    n0, n1 = rng.integers(1, 100, 2)
    lam = float(10 ** rng.uniform(-1, 1))
    C = np.linalg.inv(lam * np.linalg.inv(np.array([[1, k], [k, 1]])) + np.diag([n0 / S0, n1 / S0]))
    if n0 != n1:
        bad += (C[1, 1] > C[0, 0]) != (n0 > n1)
OUT["T2B_ii_two_winners"] = dict(violations=int(bad), trials=20000)
# (iii) same old precision, different refit precision
rng = np.random.default_rng(4)
D, d = 256, 32
W0, W1 = rng.standard_normal((2, d, D))
h = rng.standard_normal(D)
v = rng.standard_normal(D)
v -= W0.T @ np.linalg.solve(W0 @ W0.T, W0 @ v)  # v in ker W0
f = RFF(d, 512, LS, rng)
old = [f(unit(W0 @ x)) for x in (h, h + 2 * v)]
new = [f(unit(W1 @ x)) for x in (h, h + 2 * v)]
OUT["T2B_iii"] = dict(old_precision_diff=float(np.abs(np.outer(old[0], old[0]) - np.outer(old[1], old[1])).max() / S0), refit_precision_diff_fro=float(np.linalg.norm(np.outer(new[0], new[0]) - np.outer(new[1], new[1])) / S0))

# ---------------------------------------------------------------- Theorem 3 and Proposition 1
rng = np.random.default_rng(5)
viol = 0
for _ in range(2000):
    Dn, nb = 2000, int(rng.integers(1, 20))
    tau, ds = float(rng.uniform(1, 20)), float(rng.uniform(0.05, 3))
    sem = rng.uniform(0, 1, Dn - nb)
    hub = sem.max() + ds + rng.exponential(0.2, nb)
    x = tau * np.r_[hub, sem]
    w = np.exp(x - x.max())
    w /= w.sum()
    viol += w[:nb].sum() < 1 / (1 + (Dn - nb) / nb * math.exp(-tau * ds)) - 1e-12
OUT["T3_1"] = dict(violations=viol, trials=2000, max_nonhub_weight_tau20_ds10_D32768=float(32767 * math.exp(-200)))


def lse(x: np.ndarray, tau: float) -> float:
    m = (tau * x).max()
    return float((m + math.log(np.exp(tau * x - m).mean())) / tau)


e1, e50 = np.zeros(16384), np.zeros(16384)
e1[0], e50[:50] = 3.0, 3.0
OUT["T3_3"] = dict(bias=lse(e50, 20) - lse(e1, 20), limit=math.log(50) / 20)
q = []
for _ in range(2000):
    x = np.zeros(4096)
    s = int(rng.integers(1, 80))
    x[:s] = rng.exponential(1.0, s)
    tau = float(10 ** rng.uniform(-2, 2))
    u = lse(x, tau)
    ok = x.max() - math.log(x.size) / tau - 1e-9 <= u <= x.max() + 1e-9
    y = tau * x
    w0 = (x.size - s) / np.exp(y - y.max()).sum() * math.exp(-y.max()) if y.max() < 700 else 0.0
    ok &= w0 >= (x.size - s) / ((x.size - s) + s * math.exp(min(700, tau * x.max()))) - 1e-12
    q.append(ok)
OUT["T3_4"] = dict(violations=int(2000 - sum(q)), trials=2000)
zf = lambda fr, cv: (1 - fr) / math.sqrt(fr * (cv * cv + 1 - fr))
fr, cv = 0.01, 0.35
N = 4_000_000
a = np.zeros(N)
on = rng.random(N) < fr
shape = 1 / cv**2
a[on] = rng.gamma(shape, 1 / shape, on.sum())
OUT["T3_5"] = dict(z_1e5=zf(1e-5, cv), z_1e2=zf(1e-2, cv), ratio=zf(1e-5, cv) / zf(1e-2, cv), sample_z_1e2=float((1 - a.mean()) / a.std()))
del a, on
act = rng.gamma(4, 1, (4000, 64)) * (rng.random((4000, 64)) < 0.05)
cg = 10 ** rng.uniform(-3, 3, 64)
q75 = lambda A: np.array([np.quantile(c[c > 0], 0.75) for c in A.T])
OUT["P1"] = dict(gauge_err=float(np.abs(np.tanh(act / q75(act)) - np.tanh(act * cg / q75(act * cg))).max()), tanh1=math.tanh(1.0))
t1 = math.tanh(1.0)
s1, s10 = np.zeros(256), np.zeros(256)
s1[0], s10[:10] = t1, t1
hub = np.zeros(256)
hub[0], hub[1] = t1, math.tanh(0.5)
wh = np.exp(15 * hub)
wh /= wh.sum()
low = np.zeros(256)
low[0] = math.tanh(0.1)
wl = np.exp(15 * low)
wl /= wl.sum()
OUT["P1_remaining"] = dict(dup10_gain=lse(s10, 15) - lse(s1, 15), log10_over_tau=math.log(10) / 15, hub_weight=float(wh[0]), sem_weight=float(wh[1]), zero_weight=float(wl[1:].sum()))

# ---------------------------------------------------------------- Proposition 2
rng = np.random.default_rng(6)
rk, rf = 0.0, 0.0
f = RFF(128, 1024, LS, rng)
ex = 0
for t in range(4000):
    V = 2 if t < 3000 else int(rng.integers(3, 6))
    z = unit(unit(rng.standard_normal(128)) + 10 ** rng.uniform(-2, 0.5) * unit(rng.standard_normal((V, 128))))
    vz = ((z - z.mean(0)) ** 2).sum(1).mean()
    vk = (1 - kern(z, z)).mean()
    F = f(z)
    vf = ((F - F.mean(0)) ** 2).sum(1).mean()
    rk = max(rk, vk / min(1.0, KBAR * vz))
    rf = max(rf, vf / (KBAR * vz))
    ex += vf > KBAR * vz
OUT["P2"] = dict(kernel_max_ratio_to_bound=rk, features_max_ratio_to_bound=rf, share_exceeding=ex / 4000)

# ---------------------------------------------------------------- Theorem 4
rng = np.random.default_rng(7)
mx = 0.0
for _ in range(20000):
    e, aj, dv = 10 ** rng.uniform(-3, 0), 10 ** rng.uniform(-1, 1), 10 ** rng.uniform(-3, 0)
    V = dv * rng.uniform(1, 2)
    r = info(e, S0 + aj * V) / info(e, S0)
    b = info(e, S0 + aj * dv) / info(e, S0)
    assert r <= b + 1e-15 and b < 1
    mx = max(mx, float(b))
OUT["T4_1"] = dict(violations=0, max_bound=mx, unequal_example=float(info(1.0, S0 + 0.5) / info(1 / (1 + 20 / S0), S0)))
g = {}
for V in range(2, 9):
    for m, name in ((1.0, "at"), (0.9, "below")):
        k = m / math.sqrt(V - 1)
        best = max(np.mean(u := np.r_[dl, np.zeros(V - 1)]) - k * u.std() for dl in np.linspace(0, 2, 201))
        g.setdefault(name, []).append(float(best))
u = rng.standard_normal((100000, 2))
OUT["T4_2"] = dict(max_gain_at_threshold=max(g["at"]), min_over_V_peak_gain_at_090=min(g["below"]), min_identity_err=float(np.abs(u.mean(1) - u.std(1) - u.min(1)).max()))


# ---------------------------------------------------------------- Proposition 3
def insert(bk: list, z: np.ndarray, key: tuple, K: int = 3, tau: float = 0.995, cl: float = 0.9995, db: float = 5e-4) -> tuple[bool, tuple | None]:
    """The archive rule; returns (had a duplicate, key that was displaced)."""
    cs = [float(z @ b[0]) for b in bk]
    j = int(np.argmax(cs)) if cs else -1
    dup = bool(cs) and cs[j] >= tau
    old = None
    if dup:
        better = key[0] > bk[j][1][0] + db if cs[j] >= cl else key > bk[j][1]
        if better:
            old, bk[j] = bk[j][1], (z, key)
    elif len(bk) < K:
        bk.append((z, key))
    elif key > bk[-1][1]:
        old, bk[-1] = bk[-1][1], (z, key)
    bk.sort(key=lambda b: b[1], reverse=True)
    return dup, old


rng = np.random.default_rng(8)
v = [0, 0, 0]
two = 0
runs = 400
for r in range(runs):
    d = int(rng.choice([2, 4, 16]))
    bk: list = []
    z = unit(rng.standard_normal(d))
    seen2 = False
    for t in range(100):
        base = bk[int(rng.integers(len(bk)))][0] if bk and rng.random() < 0.9 else unit(rng.standard_normal(d))
        c = unit(base + 10 ** rng.uniform(-2.5, -0.5) * unit(rng.standard_normal(d)))
        top, n = (bk[0][1][0] if bk else -np.inf), len(bk)
        key = (round(float(rng.random()), 2), round(float(rng.random()), 2), float(rng.random()))
        dup, old = insert(bk, c, key)
        v[0] += bk[0][1][0] < top
        v[1] += old is not None and key[0] < old[0]
        v[2] += dup and len(bk) != n
        G = np.array([b[0] for b in bk])
        G = G @ G.T - np.eye(len(bk))
        seen2 |= bool((G >= 0.9995).any())
    two += seen2
bk = []
for deg, s in ((0, 0.5), (6, 0.9), (2.9, 0.6), (4.4, 0.7)):
    a = math.radians(deg)
    insert(bk, np.array([math.cos(a), math.sin(a)]), (s, s, s))
OUT["P3"] = dict(insertions=runs * 100, violations=v, runs_with_two_clones=two, runs=runs, example_len=len(bk), example_cos=float(bk[0][0] @ bk[1][0]))

# ---------------------------------------------------------------- Proposition 4: one masked edit of a small sparse-support net
rng = np.random.default_rng(9)
nin, nh, no = 6, 5, 4
X = rng.standard_normal((200, nin))
supp1 = np.zeros((nh, nin), bool)
supp2 = np.zeros((no, nh), bool)
for j in range(nh):
    supp1[j, rng.choice(nin, 2, replace=False)] = True
for i in range(no):
    supp2[i, i] = True  # hidden unit 5 has no outgoing weight
W1, W2 = rng.standard_normal((nh, nin)) * supp1, rng.standard_normal((no, nh)) * supp2


def fwd(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    H = np.tanh(X @ A.T)
    return H, H @ B.T


Y0 = fwd(W1, W2)[1]
Yt = Y0[:, 0] + 0.3 * np.sin(X[:, 1])


def grads(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    H, Y = fwd(A, B)
    e = np.zeros_like(Y)
    e[:, 0] = 2 * (Y[:, 0] - Yt) / len(X)  # only output 1 is in the loss
    return ((e @ B) * (1 - H * H)).T @ X, e.T @ H


def two_steps(opt: str, eta: float) -> dict[str, float]:
    b1, b2, ep = 0.9, 0.999, 1e-8
    th = [W1.copy(), W2.copy()]
    m, s = [0 * W1, 0 * W2], [0 * W1, 0 * W2]
    gs, disp = [], []
    for t in (1, 2):
        g = grads(*th)
        new = []
        for i in (0, 1):
            m[i] = b1 * m[i] + (1 - b1) * g[i]
            s[i] = b2 * s[i] + (1 - b2) * g[i] ** 2
            st = eta * (m[i] / (1 - b1**t)) / (np.sqrt(s[i] / (1 - b2**t)) + ep) if opt == "adam" else eta * g[i]
            new.append(th[i] - st)
        gs.append(g)
        disp.append([new[i] - th[i] for i in (0, 1)])
        th = new
    off2, off1 = ~supp2, ~supp1
    a = off2 & (gs[0][1] != 0)
    c = off1 & (gs[0][0] == 0) & (gs[1][0] != 0)
    return dict(n_out_off=int(off2.sum()), n_out_grad=int(a.sum()), step1_min=float(np.abs(disp[0][1][a]).min() / eta), step1_max=float(np.abs(disp[0][1][a]).max() / eta), g1_min=float(np.abs(gs[0][1][a]).min()), g1_max=float(np.abs(gs[0][1][a]).max()), n_step2=int(c.sum()), step2_min=float(np.abs(disp[1][0][c]).min() / eta), step2_max=float(np.abs(disp[1][0][c]).max() / eta), step2_abs=float(np.abs(disp[1][0][c]).mean()), step1_abs=float(np.abs(disp[0][1][a]).mean()))


ad, sg, sg2 = two_steps("adam", 1e-3), two_steps("sgd", 1e-3), two_steps("sgd", 1e-4)
OUT["P4"] = dict(adam=ad, sgd=sg, predicted_step2=math.sqrt(1.999) / 1.9, sgd_step1_scaling=sg["step1_abs"] / sg2["step1_abs"], sgd_step2_scaling=sg["step2_abs"] / sg2["step2_abs"])

# ---------------------------------------------------------------- capacity of the feature posterior (not a theorem)
rng = np.random.default_rng(10)
cap_rows = []
for name, p, N, d, ls in (("Track 2A", 1024, 1800, 128, LS), ("Track 1", 512, 3116, 64, np.array([0.4, 0.8, 1.4])), ("Track 3", 256, 5320, 32, np.array([0.5, 0.9, 1.4]))):
    Z, U = unit(rng.standard_normal((N, d))), unit(rng.standard_normal((300, d)))
    f = RFF(d, p, ls, rng)
    A, B = f(Z), f(U)
    S = np.linalg.inv(np.eye(p) + A.T @ A / S0)
    vf = [float(np.einsum("ij,jk,ik->i", M, S, M).mean()) for M in (B, A[:300])]
    L = np.linalg.cholesky(kern(Z, Z, ls) + S0 * np.eye(N))
    vk = [float(1 - (np.linalg.solve(L, kern(Z, M, ls)) ** 2).sum(0).mean()) for M in (U, Z[:300])]
    cap_rows.append(dict(track=name, p=p, N=N, features_ratio=vf[0] / vf[1], kernel_ratio=vk[0] / vk[1]))
OUT["capacity"] = cap_rows
OUT["seconds"] = round(time.time() - T0, 1)
TEXT = json.dumps(OUT, indent=1, default=lambda x: x.item())
if len(sys.argv) > 1:
    with open(sys.argv[1], "w", encoding="utf-8") as fh:
        fh.write(TEXT)
else:
    print(TEXT)
