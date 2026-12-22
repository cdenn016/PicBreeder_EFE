r"""Numerical checks of the theorems of the merged draft, as they are now stated.

Self-contained: numpy only, float64, fixed seeds, at most 4 threads, under a minute. Nothing here touches a language
model. Every row is either an identity evaluated on random synthetic input, or a simulation of a stated recursion or
of synthetic data. The registered routing figures are not computed here; they are read by hand from the stored
summaries of Suite C2 and printed beside the synthetic ones in the manuscript.

Usage::

    python llm_efe_picbreeder/scripts/check_theorems_merged_draft.py [OUT.json]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import json
import math
import sys
import time

import numpy as np

T0 = time.time()
OUT: dict[str, dict[str, float]] = {}
TAU, DZ = 0.15, 0.05  # deadzone half-width and smoothing


def put(key: str, **kw: float) -> None:
    OUT[key] = {k: float(v) for k, v in kw.items()}
    print(key, {k: float(f"{float(v):.6g}") for k, v in kw.items()})


def unit(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x / np.linalg.norm(x, axis=axis, keepdims=True)


def proj(D: np.ndarray) -> np.ndarray:
    """Orthonormal basis of col(D)."""
    return np.linalg.svd(D, full_matrices=False)[0][:, : np.linalg.matrix_rank(D)]


def lsm(z: np.ndarray) -> np.ndarray:
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def kl(z0: np.ndarray, z1: np.ndarray) -> np.ndarray:
    a, b = lsm(z0), lsm(z1)
    return (np.exp(a) * (a - b)).sum(-1)


def phi(f: np.ndarray) -> np.ndarray:
    s = np.maximum(0.0, np.abs(f) - TAU)
    return np.sign(f) * s**2 / (s + DZ)


def dphi(f: np.ndarray) -> np.ndarray:
    s = np.maximum(0.0, np.abs(f) - TAU)
    return (s**2 + 2 * s * DZ) / (s + DZ) ** 2


def cap(v: np.ndarray, R: np.ndarray, hard: bool = False) -> np.ndarray:
    r = np.linalg.norm(v, axis=-1, keepdims=True)
    q = np.where(r > 0, r, 1.0)
    return np.where(r > 0, np.minimum(1.0, R / q) if hard else R * np.tanh(q / R) / q, 1.0) * v


# ------------------------------------------------------------------ a small masked graft with an exact backward pass
class Graft:
    r"""x -> tanh layers -> f in R^K -> v = ||h|| g phi(f) D^T -> smooth cap -> h' = h + dh -> z = W_U h'."""

    def __init__(self, W, M, D, WU, gain, rho):
        self.W = [w * m for w, m in zip(W, M)]
        self.M, self.D, self.WU, self.g, self.rho = M, D, WU, gain, rho

    def f(self, x):
        a = [x]
        for i, w in enumerate(self.W):
            y = a[-1] @ w.T
            a.append(y if i == len(self.W) - 1 else np.tanh(y))
        return a

    def dh(self, x, h):
        n = np.linalg.norm(h, axis=-1, keepdims=True)
        return cap(self.g * n * phi(self.f(x)[-1]) @ self.D.T, self.rho * n)

    def z(self, x, h):
        return (h + self.dh(x, h)) @ self.WU.T

    def grad(self, x, h, y, xoff=None, margin=0.10, lam=1.0):
        a = self.f(x)
        n = np.linalg.norm(h, axis=-1, keepdims=True)
        R = self.rho * n
        v = self.g * n * phi(a[-1]) @ self.D.T
        p = np.exp(lsm((h + cap(v, R)) @ self.WU.T))
        p[np.arange(len(y)), y] -= 1.0
        gh = p @ self.WU / len(y)
        r = np.linalg.norm(v, axis=-1, keepdims=True)
        vh = np.where(r > 0, v / np.where(r > 0, r, 1), 0)
        q = np.where(r > 0, r / R, 1e-9)
        par = (vh * gh).sum(-1, keepdims=True)
        gv = vh * par / np.cosh(q) ** 2 + np.tanh(q) / q * (gh - vh * par)
        G = self._back(a, self.g * n * dphi(a[-1]) * (gv @ self.D))
        if xoff is not None:
            b = self.f(xoff)
            e = np.maximum(0, np.abs(b[-1]) - margin)
            G = [s + t for s, t in zip(G, self._back(b, lam * 2 * e * np.sign(b[-1]) / len(xoff)))]
        return G

    def _back(self, a, d):
        G = [None] * len(self.W)
        for i in range(len(self.W) - 1, -1, -1):
            G[i] = d.T @ a[i]
            if i:
                d = (d @ self.W[i]) * (1 - a[i] ** 2)
        return G


def train(net: Graft, batches, eta: float, opt: str, masked: bool = True, b1=0.9, b2=0.999, eps=1e-8, log=None):
    m = [np.zeros_like(w) for w in net.W]
    v = [np.zeros_like(w) for w in net.W]
    for s, b in enumerate(batches, 1):
        G = net.grad(*b)
        if log is not None:
            log.append((G, [w.copy() for w in net.W]))
        for i, g in enumerate(G):
            g = g * net.M[i] if masked else g
            if opt == "adam":
                m[i] = b1 * m[i] + (1 - b1) * g
                v[i] = b2 * v[i] + (1 - b2) * g**2
                net.W[i] = net.W[i] - eta * (m[i] / (1 - b1**s)) / (np.sqrt(v[i] / (1 - b2**s)) + eps)
            else:
                net.W[i] = net.W[i] - eta * g
    return net


# ================================================================== fixed spans
def fixed() -> None:
    rng = np.random.default_rng(1)
    # ---- F1 containment; F4 Jacobian
    d, K, rho = 256, 8, 0.25
    leak = over = gersh = 0.0
    for _ in range(200):
        D = unit(rng.normal(size=(d, K)) + 0.3 * rng.normal(size=(d, 1)), 0)
        Q = proj(D)
        h = rng.normal(size=d) * 10
        c = rng.normal(size=K) * np.linalg.norm(h) * rng.choice([0.01, 0.1, 1.0])
        v = D @ c
        mu = np.abs(D.T @ D - np.eye(K)).max()
        gersh = max(gersh, np.linalg.norm(v) / (math.sqrt(1 + (K - 1) * mu) * np.linalg.norm(c)))
        for hard in (False, True):
            e = cap(v, rho * np.linalg.norm(h), hard)
            leak = max(leak, np.linalg.norm(e - Q @ (Q.T @ e)) / np.linalg.norm(e))
            over = max(over, np.linalg.norm(e) / (rho * np.linalg.norm(h)))
    put("F1_containment", max_leak=leak, max_norm_over_cap=over, max_gershgorin_ratio=gersh)

    # ---- F2 angle: bound in R^d, and what an edit inside the span can reach
    lo = 1.0
    for _ in range(20000):
        h = unit(rng.normal(size=16))
        e = unit(rng.normal(size=16)) * rho * rng.uniform() ** 0.1
        lo = min(lo, h @ (h + e) / np.linalg.norm(h + e))
    h = unit(rng.normal(size=d))
    u = rng.normal(size=d)
    u = unit(u - h * (h @ u))
    e = -(rho**2) * h + rho * math.sqrt(1 - rho**2) * u
    put("F2_angle", bound=math.sqrt(1 - rho**2), min_cos_random=lo, extremal_err=abs(h @ (h + e) / np.linalg.norm(h + e) - math.sqrt(1 - rho**2)), extremal_norm_err=abs(np.linalg.norm(e) - rho))
    D = unit(rng.normal(size=(d, K)), 0)
    Q = proj(D)
    for tag, share, r_ in (("g3", None, 0.0381970198), ("g2", None, 0.0975)):
        share = ARGS[tag]
        a = Q @ unit(rng.normal(size=K))
        b = rng.normal(size=d)
        b = unit(b - Q @ (Q.T @ b))
        h = share * a + math.sqrt(1 - share**2) * b
        # in-span edits: angle psi to P_D h, length s <= rho
        psi, s = np.meshgrid(np.linspace(0, math.pi, 4001), np.linspace(0, r_, 201))
        ip = s * share * np.cos(psi)
        nn = np.sqrt(1 + 2 * ip + s**2)
        put(f"F2_inspan_{tag}", share_PDh=share, rho=r_, bound=math.sqrt(1 - r_**2), min_cos_in_span=((1 + ip) / nn).min(),
            one_minus_bound=1 - math.sqrt(1 - r_**2), one_minus_min_cos=1 - ((1 + ip) / nn).min(), norm_lo=nn.min(), norm_hi=nn.max())

    # ---- F3 isotropic interference does not depend on the span
    d3 = 1152
    D = unit(rng.normal(size=(d3, K)), 0)
    Q = proj(D)
    e_in, e_any = Q @ unit(rng.normal(size=K)), unit(rng.normal(size=d3))
    acc = np.zeros(3)
    n = 0
    for _ in range(40):
        w = unit(rng.normal(size=(5000, d3)))
        acc += [((w @ e_in) ** 2).sum(), ((w @ e_any) ** 2).sum(), ((w @ Q) ** 2).sum()]
        n += 5000
    put("F3_isotropic", in_span_times_d=acc[0] / n * d3, generic_times_d=acc[1] / n * d3, worst_case_in_span_times_d=acc[2] / n * d3, draws=n)

    # ---- F4 radial derivative of the two caps at twice the cap radius
    v0, t = unit(rng.normal(size=d)), 1e-6
    radial = {hard: (np.linalg.norm(cap((2 + t) * v0, 1.0, hard)) - np.linalg.norm(cap((2 - t) * v0, 1.0, hard))) / (2 * t) for hard in (False, True)}
    put("F4_radial_derivative", smooth=radial[False], sech2_2=1 / math.cosh(2) ** 2, hard=radial[True])

    # ---- F5 lemma, F6 tail KL
    top = 0.0
    for _ in range(4000):
        k = rng.integers(2, 40)
        p = rng.dirichlet(np.full(k, rng.choice([0.05, 0.3, 1.0])))
        top = max(top, np.linalg.eigvalsh(np.diag(p) - np.outer(p, p))[-1])
    p = np.r_[0.5, 0.5, np.zeros(10)]
    put("F5_lemma", max_eig_random=top, eig_two_point=np.linalg.eigvalsh(np.diag(p) - np.outer(p, p))[-1])
    A, W = rng.normal(size=(40, 24)) / 5, rng.normal(size=(60, 40)) / 6
    L = np.linalg.norm(A, 2) * np.linalg.norm(W, 2)
    x = rng.normal(size=(20000, 24))
    e = rng.normal(size=(20000, 24)) * rng.choice([0.01, 0.1, 1.0], size=(20000, 1))
    z0, z1 = np.tanh(x @ A.T) @ W.T, np.tanh((x + e) @ A.T) @ W.T
    K_ = kl(z0, z1)
    zz = np.array([0.0, 0.0] + [-60.0] * 8)
    dz = np.array([1e-3, -1e-3] + [0.0] * 8)
    put("F6_tail_kl", max_kl_over_quarter_dz2=(K_ / (0.25 * ((z1 - z0) ** 2).sum(-1))).max(), max_kl_over_bound=(K_ / (0.25 * L**2 * (e**2).sum(-1))).max(),
        sharp_ratio=kl(zz, zz + dz) / (0.25 * (dz**2).sum()))

    # ---- F7 port theorem part 1. K channels, disjoint sub-circuits, K input blocks
    def world(cross: float, seed: int = 5, train_cross: float = 0.0):
        r = np.random.default_rng(seed)
        K, b, hid, d, V = 4, 3, 3, 32, 20
        D = unit(r.normal(size=(d, K)), 0)
        WU = r.normal(size=(V, d)) / 3
        M = [np.kron(np.eye(K), np.ones((hid, b))), np.kron(np.eye(K), np.ones((1, hid)))]
        W = [np.abs(r.normal(size=(K * hid, K * b))) * 0.5, np.abs(r.normal(size=(K, K * hid))) * 0.5]

        def data(k, n, amp=1.0):
            x = np.zeros((n, K * b))
            x[:, k * b : (k + 1) * b] = np.abs(r.normal(size=(n, b))) * amp + 0.3 * amp
            return x, r.normal(size=(n, d))

        net = Graft(W, M, D, WU, 0.5, 0.5)
        tr = [(*data(0, 16), np.full(16, 7), data(0, 8, 0.02)[0]) for _ in range(60)]
        for b_ in tr:  # small inputs of the other blocks on the edited prompts; their channels stay inside the deadzone
            b_[0][:, b:] = train_cross * np.abs(r.normal(size=(16, (K - 1) * b)))
        ev = [data(k, 64) for k in range(K)]
        for k in range(1, K):
            ev[k][0][:, :b] = cross * np.abs(r.normal(size=(64, b)))
        return net, tr, ev, np.linalg.norm(WU, 2)

    for tag, cross in (("closed", 0.0), ("open", 1.0)):
        for opt, eta in (("adam", 0.005), ("sgd", 0.05)):
            net, tr, ev, L = world(cross)
            w0 = [w.copy() for w in net.W]
            old = [(net.z(x, h), net.f(x)[-1], h) for x, h in ev]
            train(net, tr, eta, opt)
            outside = max(np.abs(net.W[0] - w0[0])[3:].max(), np.abs(net.W[1] - w0[1])[1:].max())
            moved = max(np.abs(net.W[i] - w0[i]).max() for i in (0, 1))
            KL, BD, worst = 0.0, 0.0, 0.0
            lam = np.linalg.eigvalsh(net.D.T @ net.D)[-1]
            for k in range(1, 4):
                z, f, h = old[k]
                q = kl(z, net.z(ev[k][0], h))
                bd = 0.25 * L**2 * lam * (np.linalg.norm(h, axis=-1) * net.g) ** 2 * ((net.f(ev[k][0])[-1] - f) ** 2).sum(-1)
                KL, BD = KL + q.mean() / 3, BD + bd.mean() / 3
                worst = max(worst, np.max(q / np.maximum(bd, 1e-300)) if cross else 0)
            put(f"F7_isolation_{tag}_{opt}", max_move_edited=moved, max_move_outside_Aj=outside, untouched_kl=KL, bound_all_channels=BD, max_kl_over_bound=worst)
    # overlapping sub-circuits: channel 2 = 0.30 tanh(w u) opens once the shared weight w passes the point where 0.30 tanh(w) = tau
    put("F7_overlap_opening", shared_weight_at_opening=math.atanh(TAU / 0.30))

    # ---- F8 awakening: output edge starts at zero, so the weight above it has zero gradient at step 1
    res, open_other = {}, 0.0
    for opt, etas in (("adam", (0.005, 0.0025)), ("sgd", (0.05, 0.025))):
        for eta in etas:
            net, tr, ev, _ = world(0.0, train_cross=0.02)
            open_other = max(open_other, max(np.abs(net.f(b_[0])[-1][:, 1:]).max() for b_ in tr[:3]))
            net.M = [np.ones_like(m) for m in net.M]
            log: list = []
            train(net, tr[:3], eta, opt, masked=False, log=log)
            G1, W1 = log[0]
            G2, W2 = log[1]
            _, W3 = log[2]
            # weights from input block 0 into hidden units of the other blocks: off-support, no path to output 0 at step 1
            sel = np.zeros_like(G1[0], bool)
            sel[3:, :3] = True
            first = np.abs(W2[1] - W1[1])[0, 3:]  # row 0, off-support output weights, step 1
            res[(opt, eta)] = (np.abs(G1[0][sel]).max(), first.mean() / eta, np.abs(W3[0] - W2[0])[sel].mean(), np.abs(np.abs(W3[0] - W2[0])[sel] / eta - math.sqrt(1.999) / 1.9).max())
    put("F8_adam", max_other_channel=open_other, grad_step1=res[("adam", 0.005)][0], step1_move_over_eta=res[("adam", 0.005)][1], step2_move_over_eta=res[("adam", 0.005)][2] / 0.005,
        predicted=math.sqrt(1.999) / 1.9, max_dev=res[("adam", 0.005)][3], halving_eta_ratio=res[("adam", 0.005)][2] / res[("adam", 0.0025)][2])
    put("F8_sgd", grad_step1=res[("sgd", 0.05)][0], step1_move_over_eta=res[("sgd", 0.05)][1], step2_move_over_eta=res[("sgd", 0.05)][2] / 0.05,
        halving_eta_ratio=res[("sgd", 0.05)][2] / res[("sgd", 0.025)][2])

    # ---- F9 evolution observer
    lam, nn, s2, ls, d0 = 1.0, 64, 0.05, (0.4, 0.8, 1.4), 0.25
    P = 256
    w = np.concatenate([rng.normal(size=(P // 3 + 1, 65)) / l for l in ls])[:P]
    ph = rng.uniform(0, 2 * math.pi, P)
    feat = lambda x: math.sqrt(2 / P) * np.cos(x @ w.T + ph)
    e0 = np.r_[np.zeros(64), 1.0]
    lift = lambda dl: np.c_[dl, np.full(len(dl), d0)] / np.sqrt((dl**2).sum(-1, keepdims=True) + d0**2)
    Lam = lam * np.eye(P) + nn / s2 * np.outer(feat(e0), feat(e0))
    S = np.linalg.inv(Lam)
    worst, probe = 0.0, feat(lift(rng.normal(size=(200, 64)) * 0.1))
    I0 = 0.5 * np.log1p(np.einsum("ij,jk,ik->i", probe, S, probe) / s2)
    rise = -1e9
    for _ in range(25):
        F = feat(lift(rng.normal(size=(4, 64)) * rng.choice([0.01, 0.1, 1.0])))
        S1 = S - S @ F.T @ np.linalg.solve(s2 * np.eye(4) + F @ S @ F.T, F @ S)
        S1 = (S1 + S1.T) / 2
        worst = min(worst, np.linalg.eigvalsh(S - S1)[0])
        I1 = 0.5 * np.log1p(np.einsum("ij,jk,ik->i", probe, S1, probe) / s2)
        rise, I0, S = max(rise, (I1 - I0).max()), I1, S1
    kap = np.mean([l**-2.0 for l in ls])
    kern = lambda a, b: np.mean([np.exp(-((a[:, None] - b[None]) ** 2).sum(-1) / (2 * l * l)) for l in ls], 0) / lam
    viol, tight = 0.0, 0.0
    for eps in (1e-5, 0.01, 0.05, 0.1, 0.2):
        for _ in range(100):
            z = lift(unit(rng.normal(size=(2, 64))) * eps * d0)
            # mean feature of two splits; variance after n_null observations at the anchor
            k0 = kern(z, e0[None])[:, 0].mean()
            var = kern(z, z).mean() - k0**2 / (1 / lam + s2 / nn)
            tight = max(tight, var / (s2 / (nn + lam * s2) + kap * eps**2 / lam))
    sp = lambda V, D_: (D_ / V) - (V - 1) ** -0.5 * np.std(np.r_[D_, np.zeros(V - 1)])
    put("F9_observer", min_eig_drop=worst, max_info_increase=rise, max_var_over_bound=tight, spike_gain_max=max(abs(sp(V, 1.0)) for V in range(2, 9)),
        ddof1_excess=1 / math.sqrt(2) - 0.5)


# ================================================================== task-adaptive spans
def adaptive() -> None:
    rng = np.random.default_rng(2)
    # ---- A1 linearized optimum and margin bound
    d, K = 128, 8
    e_lin = ratio = 0.0
    for _ in range(300):
        D = unit(rng.normal(size=(d, K)), 0)
        Q = proj(D)
        g = rng.normal(size=d)
        H = rng.normal(size=(d, d)) / 10
        H = (H + H.T) / 2
        R = 0.7
        Pg = Q @ (Q.T @ g)
        e_lin = max(e_lin, abs(g @ (R * unit(Pg)) - R * np.linalg.norm(Pg)))
        v = Q @ unit(rng.normal(size=(2000, K))).T * R * rng.uniform(size=2000)
        dM = g @ v + 0.5 * np.einsum("ij,ij->j", v, H @ v)
        ratio = max(ratio, (dM / (R * np.linalg.norm(Pg) + 0.5 * np.linalg.norm(H, 2) * R * R)).max())
    put("A1_margin", linear_err=e_lin, max_margin_over_bound=ratio)
    # ---- A2 random direction against a fixed span
    for tag, d_ in (("g3", 1152), ("g2", 2304)):
        n = 2_000_000
        U = rng.chisquare(8, n)
        c2 = U / (U + rng.chisquare(d_ - 8, n))
        g = 4.0
        lhs = g**4 * ((d_ - g * 8) / (d_ - 8)) ** ((d_ - 8) / 2)
        put(f"A2_isotropic_{tag}", mean_cos2=c2.mean(), K_over_d=8 / d_, tail_prob_gamma4=(c2 >= 4 * 8 / d_).mean(), chernoff_exact=lhs, chernoff_bound=math.exp(4 * (1 - g + math.log(g))))
    # ---- A3 nested gain and block inner products
    err = rat = 0.0
    for _ in range(200):
        D = unit(rng.normal(size=(d, 12)) + 0.5 * rng.normal(size=(d, 1)), 0)
        g = rng.normal(size=d)
        for m in (3, 7):
            Q = proj(D[:, :m])
            q = D[:, m] - Q @ (Q.T @ D[:, m])
            Q1 = proj(D[:, : m + 1])
            err = max(err, abs((np.linalg.norm(Q1.T @ g) ** 2 - np.linalg.norm(Q.T @ g) ** 2 - (q @ g) ** 2 / (q @ q)) / (g @ g)))
        A, B = D[:, :6], D[:, 6:]
        C = np.linalg.norm(B.T @ A, 2) / np.linalg.svd(A)[1][-1] / np.linalg.svd(B)[1][-1]
        a, b = A @ rng.normal(size=(6, 200)), B @ rng.normal(size=(6, 200))
        rat = max(rat, (np.abs((a * b).sum(0)) / np.linalg.norm(a, axis=0) / np.linalg.norm(b, axis=0)).max() / C)
    put("A3_nested_coherence", gain_err=err, max_inner_over_bound=rat)
    # ---- A4 minimum-norm edits
    e1 = 0.0
    for _ in range(300):
        D = unit(rng.normal(size=(d, 32)), 0)
        Q = proj(D)
        g = rng.normal(size=d)
        Pg = Q @ (Q.T @ g)
        cs = np.linalg.norm(Pg) / np.linalg.norm(g)
        fr, sa = g / (g @ g), Pg / (Pg @ Pg)
        e1 = max(e1, abs(np.linalg.norm(sa) / np.linalg.norm(fr) * cs - 1), abs(np.linalg.norm(fr - Q @ (Q.T @ fr)) / np.linalg.norm(fr) - math.sqrt(1 - cs**2)), abs(g @ sa - 1))
    put("A4_min_norm", max_err=e1)
    # ---- A5 reconstruction residual with a tied JumpReLU autoencoder
    # counterexample to the bound without the sign condition: orthonormal d1, u; h = d1 + 0.7 u; edit -0.7 u; task span {d1}
    I2 = np.eye(8)
    rec = lambda x, Dd, th, bd: (lambda a: (np.where(a > th, a, 0.0) @ Dd.T + bd, a > th))((x - bd) @ Dd)
    h = I2[0] + 0.7 * I2[1]
    hp = h - 0.7 * I2[1]
    put("A5_counterexample", residual_before=np.linalg.norm(h - rec(h, I2, 0.0, 0 * h)[0]), residual_after=np.linalg.norm(hp - rec(hp, I2, 0.0, 0 * h)[0]), bound_without_condition=0.7,
        exact_expression=abs(0.7 + (-I2[1]) @ h))
    # one JumpReLU autoencoder with an orthonormal decoder; task span = first four atoms. h is a sparse code plus noise.
    dd, th, n = 24, 0.5, 200_000
    B = np.linalg.qr(rng.normal(size=(dd, dd)))[0]
    code = np.where(rng.uniform(size=(n, dd)) < 0.4, rng.uniform(th, 3, size=(n, dd)), 0.1 * rng.normal(size=(n, dd)))
    enc = lambda a: np.where(a > th, a, 0.0)
    r0 = np.linalg.norm(code - enc(code), axis=1)  # eps_0 ||h||
    dpar = np.zeros((n, dd))
    dpar[:, :4] = rng.normal(size=(n, 4))
    dper = np.zeros((n, dd))
    pick = rng.uniform(size=(n, dd)) < 0.1
    pick[:, :4] = False
    dper[pick] = np.where(rng.uniform(size=pick.sum()) < 0.5, -code[pick] * rng.uniform(0.8, 1.2, pick.sum()), rng.normal(size=pick.sum()) * 0.8)
    c1 = code + dpar + dper
    e = np.linalg.norm(dper, axis=1)
    hyp = (e > 0) & ~((np.abs(dper) > 0) & (c1 > th)).any(1)  # the edit direction is orthogonal to every atom active at h'
    vh = (dper * code).sum(1) / np.where(e > 0, e, 1)
    H_, H1 = code @ B.T, c1 @ B.T
    r1 = np.linalg.norm(H1 - enc(H1 @ B) @ B.T, axis=1)
    ok = hyp & (vh >= -r0)
    put("A5_random", cases=hyp.sum(), exact_violations=(hyp & (r1 < np.abs(e + vh) - 1e-9)).sum(), cases_with_sign_condition=ok.sum(), corollary_violations=(ok & (r1 < e - r0 - 1e-9)).sum(),
        cases_without_sign_condition=(hyp & ~ok).sum(), unconditioned_bound_violations=(hyp & ~ok & (r1 < e - r0 - 1e-9)).sum())
    # ---- A6 recursion, persistent and with decay after the target window
    eta, del0, lam, s0, S = 0.25, 0.35, 0.5, 3, 47
    al = lambda s: math.exp(-lam * max(0, s - s0))
    for g in (0.85, 1.08):
        a = b = del0
        ser = 0.0
        for s in range(1, S + 1):
            a, b = g * a + eta, g * b + al(s) * eta
            if s > s0:
                ser = g * ser + math.exp(-lam * (s - s0))
            if s == S - 1:
                b_prev = b
        n = S - s0
        closed = math.exp(-lam) * (g**n - math.exp(-lam * n)) / (g - math.exp(-lam))
        put(f"A6_recursion_{g}", persistent=a, limit=eta / (1 - g) if g < 1 else float("inf"), with_decay=b, growth_last_step=b / b_prev, series_err=abs(ser - closed) / closed)
    # ---- A7 rollout KL for a tail that averages over earlier positions, against the two bounds
    dm, V, npr = 16, 30, 6
    W = rng.normal(size=(V, dm)) / 3
    L = np.linalg.norm(W, 2)
    H = rng.normal(size=(npr + 41, dm))
    H = H / np.linalg.norm(H, axis=1, keepdims=True)
    E = unit(rng.normal(size=dm)) * np.linalg.norm(H, axis=1, keepdims=True)
    off = np.maximum(0, np.arange(npr + 41) - (npr - 1))
    a_ = np.array([al(s) for s in off])[:, None]
    row = {}
    for s in (20, 40):
        t = npr - 1 + s
        att = kl(W @ H[: t + 1].mean(0), W @ (H + a_ * E)[: t + 1].mean(0))
        cur = kl(W @ H[t], W @ (H + a_ * E)[t])
        # Jacobian of the mean over t+1 positions has norm L / sqrt(t+1)
        row |= {f"kl_attention_s{s}": att, f"bound_sum_s{s}": 0.25 * L**2 / (t + 1) * ((a_ * E)[: t + 1] ** 2).sum(), f"bound_current_position_only_s{s}": 0.25 * L**2 * al(s) ** 2, f"kl_current_position_tail_s{s}": cur}
    put("A7_rollout_kl", **row)

    # ---- A8 routing: the marginal event, the firing event and the pairwise bound
    n = 400_000
    # one key, one anchor equal to it, anchor scale twice as steep, gamma_0 = 1: never fires
    s = 0.6 + 0.05 * rng.normal(size=n)
    tau, b = 0.4, 10.0
    zi, z0 = b * (s - tau), 2 * b * (s - tau)
    put("A8_anchor_example", marginal_recall=(s > tau).mean(), marginal_bound=1 - math.exp(-(0.2**2) / (2 * 0.05**2)), firing_recall=((zi > 0) & (zi > z0)).mean())
    # pair with a two-valued projection: score proxy small, projection proxy not
    x = np.where(rng.uniform(size=n) < 0.5, 0.05, -0.01)
    c = 0.99
    ha = math.acos(c) / 2  # half the angle between the two keys
    mi, mj = np.array([math.cos(ha), math.sin(ha)]), np.array([math.cos(ha), -math.sin(ha)])
    ph_ = np.c_[np.sqrt(1 - x**2), x]
    si, sj = ph_ @ mi, ph_ @ mj
    D_ = (si - sj).mean()
    q = np.linalg.norm(mj - mi)
    sig_score = max(np.ptp(si), np.ptp(sj)) / 2  # bounded variable: sub-Gaussian with proxy (range/2)^2
    sig_proj = np.ptp((sj - si) / q) / 2
    f_ = lambda sg: math.exp(-max(0.0, D_) ** 2 / (4 * (1 - c) * sg**2))
    put("A8_pair_example", routed_to_j=(sj > si).mean(), mean_gap=D_, bound_score_proxy=f_(sig_score), bound_projection_proxy=f_(sig_proj), score_proxy=sig_score, projection_proxy=sig_proj)

    # ---- A9 synthetic router with N = 16 keys, four conflicting pairs, unequal scales, eight base anchors
    p_, N = 64, 16
    keys = unit(rng.normal(size=(N, p_)))
    for a in range(4):
        keys[2 * a + 1] = unit(0.6 * keys[2 * a] + 0.8 * unit(rng.normal(size=p_)))
    anc = unit(rng.normal(size=(8, p_)))
    sg = 0.10  # noise per coordinate; every projection on a unit direction is N(., sg^2)
    amp, dpara, nm = 1.0, 0.15, 0.15
    muoff = 0.0
    z_ub = math.sqrt(2 * math.log(N / 0.01))
    taus = np.full(N, muoff + sg * z_ub)
    beta = rng.uniform(0.8, 1.25, N) / sg
    b0, t0, g0 = np.full(8, 1 / sg), np.full(8, 3 * sg), 0.85
    m_ = 20000

    def fire(phi_):
        z = beta * (phi_ @ keys.T - taus)
        z0 = (b0 * (phi_ @ anc.T - t0)).max(1)
        i = z.argmax(1)
        zz = z[np.arange(len(z)), i]
        return np.where((zz > 0) & (zz > g0 * z0), i, -1), z, z0

    rec_, lb, coll, clb, margb, marg = [], [], [], [], [], []
    for i in range(N):
        x = (amp - dpara) * keys[i] + sg * rng.normal(size=(m_, p_))
        r, z, z0 = fire(x)
        mean_gap = (amp - dpara) - taus[i]
        mb = 1 - math.exp(-max(0, mean_gap) ** 2 / (2 * sg**2))
        rec_.append((r == i).mean())
        marg.append((z[:, i] > 0).mean())
        margb.append(mb)
        lb.append(mb - (g0 * z0 >= z[:, i]).mean() - sum((z[:, j] >= z[:, i]).mean() for j in range(N) if j != i))
        if i < 8:
            j = i ^ 1
            dv = beta[i] * keys[i] - beta[j] * keys[j]
            gap = (amp - dpara) * keys[i] @ dv - (beta[i] * taus[i] - beta[j] * taus[j])
            coll.append((r == j).mean())
            clb.append(math.exp(-max(0, gap) ** 2 / (2 * (dv @ dv) * sg**2)))
    off_ = sg * rng.normal(size=(400_000, p_))
    near = [(fire(nm * keys[i] + sg * rng.normal(size=(m_ // 4, p_)))[0] >= 0).mean() for i in range(N)]
    put("A9_synthetic_router", para_recall=np.mean(rec_), marginal_recall=np.mean(marg), marginal_bound=np.mean(margb), firing_lower_bound=np.mean(lb),
        pair_collision=np.mean(coll), pair_bound=np.mean(clb), pair_min_slack=min(b - a for a, b in zip(coll, clb)), near_miss=np.mean(near),
        off_topic=(fire(off_)[0] >= 0).mean(), off_union_bound=N * math.exp(-(z_ub**2) / 2))
    put("A9_schedule", **{f"z_N{k}": math.sqrt(2 * math.log(k / 0.01)) for k in (6, 12, 16)}, growth_6_to_16=math.sqrt(math.log(1600) / math.log(600)) - 1)
    u = np.linspace(0, 3, 10001)
    put("A9_soft_gate", max_tanh2_over_square=(np.tanh(u[1:]) ** 2 / u[1:] ** 2).max())

    # ---- A10 shared bank. finite-change bound, masks, isolation
    T, din, hid, m, d = 3, 4, 4, 4, 24
    D = unit(rng.normal(size=(d, T * m)), 0)
    WU = rng.normal(size=(20, d)) / 3
    L, nD = np.linalg.norm(WU, 2), np.linalg.norm(D, 2)
    x, h = rng.normal(size=(500, T * din)), rng.normal(size=(500, d))
    ones = [np.ones((T * hid, T * din)), np.ones((T * m, T * hid))]
    kr, bmax = {}, 0.0
    W = [rng.normal(size=o.shape) for o in ones]
    dW = [0.3 * rng.normal(size=o.shape) for o in ones]
    for rho in (1.0, 0.1, 0.01):
        a = Graft(W, ones, D, WU, rho / 1.5, rho)
        b = Graft([w + q for w, q in zip(W, dW)], ones, D, WU, rho / 1.5, rho)
        q = kl(a.z(x, h), b.z(x, h))
        nh = np.linalg.norm(h, axis=1)
        df = np.linalg.norm(b.f(x)[-1] - a.f(x)[-1], axis=1)
        bd = 0.25 * L**2 * np.minimum(2 * rho * nh, rho / 1.5 * nh * nD * df) ** 2
        bmax = max(bmax, (q / bd).max())
        kr[rho] = q.mean()
    put("A10_finite_change", max_kl_over_bound=bmax, kl_ratio_rho_1_to_0p1=kr[1.0] / kr[0.1], kl_ratio_rho_0p1_to_0p01=kr[0.1] / kr[0.01])

    lg = math.lgamma
    none = lambda cells, k, tot: math.exp(lg(tot - cells + 1) - lg(tot - cells - k + 1) - lg(tot + 1) + lg(tot - k + 1))
    q_in, q_out = 1 - (5 / 6) ** 16, 1 - (5 / 6) ** 64
    f_in, f_out = 1 - none(16, 768, 48 * 96), 1 - none(64, 3072, 384 * 48)
    sim = []
    for _ in range(200):
        M1 = np.zeros(48 * 96, bool)
        M1[rng.choice(48 * 96, 768, replace=False)] = True
        M2 = np.zeros(384 * 48, bool)
        M2[rng.choice(384 * 48, 3072, replace=False)] = True
        i_ = M1.reshape(48, 6, 16).any(2)
        o_ = M2.reshape(6, 64, 48).any(1).T
        c_ = (i_[:, :, None] & o_[:, None, :]).mean(0)
        sim.append(c_[~np.eye(6, dtype=bool)].mean())
    put("A11_conduits", q_out_independent=q_out, conduit_independent=q_in * q_out, conduit_fixed_count=f_in * f_out, conduit_sim_mean=np.mean(sim), conduit_sim_sd=np.std(sim, ddof=1))

    def bank(slot_leak: float, bridge: bool, seed=3):
        r = np.random.default_rng(seed)
        T, din, hid, m, d = 3, 4, 4, 4, 24
        D = unit(r.normal(size=(d, T * m)), 0)
        WU = r.normal(size=(20, d)) / 3
        M = [np.kron(np.eye(T), np.ones((hid, din))), np.kron(np.eye(T), np.ones((m, hid)))]
        BR = np.zeros_like(M[0], bool)
        if bridge:
            M[0][0, din] = 1.0  # one edge: hidden unit of block 0 reads one input of slot 1
            BR[0, din] = True
        W = [r.normal(size=M[0].shape), r.normal(size=M[1].shape) * 0.6]

        def data(k, n):
            x = r.normal(size=(n, T * din))
            g = np.full(T, slot_leak)
            g[k] = 1.0
            return x * np.repeat(g, din), r.normal(size=(n, d))

        return Graft(W, M, D, WU, 1 / 1.5, 1.0), [(*data(1, 16), np.full(16, 3)) for _ in range(40)], data(0, 200), BR

    for tag, leak, br in (("disjoint", 0.0, False), ("slot_leak", 0.2, False), ("one_bridge", 0.0, True)):
        net, tr, (x, h), BR = bank(leak, br)
        w0 = [w.copy() for w in net.W]
        z = net.z(x, h)
        train(net, tr, 0.02, "adam")
        d1, d2 = np.abs(net.W[0] - w0[0]), np.abs(net.W[1] - w0[1])
        nonbr = max(d1[:4][~BR[:4]].max(), d2[:4, :4].max())
        put(f"A12_block_{tag}", kl_on_other_task=kl(z, net.z(x, h)).mean(), max_move_block0_nonbridge=nonbr)

    # ---- A13 mean step of Adam and of momentum SGD on a gradient that is present in a fraction p of the steps
    row = {}
    for p in (1.0, 0.4, 0.15):
        mm = vv = mo = 0.0
        tot = tots = 0.0
        ns = 40000
        on = rng.uniform(size=ns) < p
        for s in range(1, ns + 1):
            g = 1e-3 * on[s - 1]
            mm, vv, mo = 0.9 * mm + 0.1 * g, 0.999 * vv + 0.001 * g * g, 0.9 * mo + g
            if s > 5000:
                tot += (mm / (1 - 0.9**s)) / (math.sqrt(vv / (1 - 0.999**s)) + 1e-8)
                tots += mo
        row |= {f"adam_step_over_eta_p{p}": tot / (ns - 5000), f"sgd_rel_p{p}": tots / (ns - 5000) / 1e-2, f"sqrt_p{p}": math.sqrt(p)}
    put("A13_intermittent", **row)


# share ||P_D h|| / ||h|| of the stored mean residual direction in the span of the eight atoms (see the ledger)
ARGS = {"g3": 0.6755, "g2": 0.02927}
if __name__ == "__main__":
    fixed()
    adaptive()
    OUT["runtime_s"] = {"s": time.time() - T0}
    print("seconds", round(time.time() - T0, 1))
    with open(sys.argv[1] if len(sys.argv) > 1 else __file__.replace(".py", ".out.json"), "w", encoding="utf-8") as fh:
        json.dump(OUT, fh, indent=1)
