"""
Markov models.

ReturnMarkovChain
    A first-order discrete Markov chain on volatility-standardised daily returns
    (z = r / σ_GARCH), so states mean the same thing in calm and stressed markets.
    States are quantile bins. The transition matrix uses Laplace smoothing, and a
    chi-square test of independence says whether today's state carries any
    information about tomorrow's at all. If it doesn't, the ensemble shrinks the
    chain's signal toward zero.

GaussianHMM
    A K-state hidden Markov model with Gaussian emissions fitted by Baum-Welch
    (scaled forward-backward). States are ordered by variance: 0 = calmest.
    Gives filtered regime probabilities, Viterbi regime history, expected regime
    durations, and a predictive mixture distribution for the next session.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2, norm

LABELS_5 = ["Strong down", "Down", "Flat", "Up", "Strong up"]


class ReturnMarkovChain:
    def __init__(self, n_states: int = 5, alpha: float = 1.0):
        self.n = n_states
        self.alpha = alpha

    def fit(self, z) -> "ReturnMarkovChain":
        z = np.asarray(z, dtype=float)
        z = z[np.isfinite(z)]
        n = self.n
        self.edges = np.quantile(z, np.linspace(0, 1, n + 1)[1:-1])
        s = np.digitize(z, self.edges)
        counts = np.zeros((n, n))
        np.add.at(counts, (s[:-1], s[1:]), 1.0)
        self.counts = counts
        sm = counts + self.alpha
        self.P = sm / sm.sum(axis=1, keepdims=True)
        self.state_mean = np.array([z[s == k].mean() if np.any(s == k) else 0.0 for k in range(n)])
        self.state_up = np.array([(z[s == k] > 0).mean() if np.any(s == k) else 0.5 for k in range(n)])
        self.base_up = float((z > 0).mean())
        self.base_mean = float(z.mean())
        # chi-square test of independence between consecutive states
        tot = counts.sum()
        exp_ = np.outer(counts.sum(1), counts.sum(0)) / max(tot, 1)
        mask = exp_ > 0
        self.chi2_stat = float(((counts - exp_)[mask] ** 2 / exp_[mask]).sum())
        self.dof = (n - 1) ** 2
        self.p_value = float(chi2.sf(self.chi2_stat, self.dof))
        # stationary distribution (left eigenvector for eigenvalue 1)
        w, v = np.linalg.eig(self.P.T)
        st = np.real(v[:, np.argmin(np.abs(w - 1))])
        self.stationary = st / st.sum()
        self.last_state = int(s[-1])
        return self

    @property
    def labels(self) -> list[str]:
        return LABELS_5 if self.n == 5 else [f"S{k}" for k in range(self.n)]

    def state_of(self, z_value: float) -> int:
        return int(np.digitize([z_value], self.edges)[0])

    def predict(self, state: int | None = None, steps: int = 1) -> dict:
        state = self.last_state if state is None else state
        Pn = np.linalg.matrix_power(self.P, steps)
        probs = Pn[state]
        exp_z = float(probs @ self.state_mean)
        p_up = float(probs @ self.state_up)
        return {"state": state, "label": self.labels[state], "probs": probs,
                "exp_z": exp_z, "exp_z_dev": exp_z - self.base_mean, "p_up": p_up, "base_up": self.base_up}

    def expected_durations(self) -> np.ndarray:
        return 1.0 / np.maximum(1.0 - np.diag(self.P), 1e-9)

    def summary(self) -> dict:
        return {
            "labels": self.labels,
            "edges_z": self.edges.tolist(),
            "transition_matrix": self.P.tolist(),
            "counts": self.counts.astype(int).tolist(),
            "stationary": self.stationary.tolist(),
            "expected_duration_days": self.expected_durations().tolist(),
            "state_mean_z": self.state_mean.tolist(),
            "state_up_freq": self.state_up.tolist(),
            "next_p_up_by_state": (self.P @ self.state_up).tolist(),
            "chi2": self.chi2_stat, "dof": self.dof, "p_value": self.p_value,
            "significant": self.p_value < 0.05,
            "current_state": self.last_state, "current_label": self.labels[self.last_state],
        }


def _prefix_products(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inclusive prefix products M_0 @ M_1 @ ⋯ @ M_t for a stack of non-negative K×K matrices.

    Hillis–Steele scan: log2(T) rounds of batched matrix products. Every partial product is
    rescaled by its largest entry and the scale kept in logs, so long products never under- or
    overflow. Returns (normalised products, log scales)."""
    P = M.astype(float, copy=True)
    m = np.maximum(P.max(axis=(1, 2)), 1e-300)
    P /= m[:, None, None]
    logs = np.log(m)
    T = len(P)
    shift = 1
    while shift < T:
        nxt = P.copy()
        nxt[shift:] = P[:-shift] @ P[shift:]
        lg = logs.copy()
        lg[shift:] = logs[:-shift] + logs[shift:]
        m = np.maximum(nxt[shift:].max(axis=(1, 2)), 1e-300)
        nxt[shift:] /= m[:, None, None]
        lg[shift:] += np.log(m)
        P, logs = nxt, lg
        shift *= 2
    return P, logs


@dataclass
class HMMParams:
    pi: np.ndarray
    A: np.ndarray
    mu: np.ndarray
    var: np.ndarray
    loglik: float = float("-inf")


class GaussianHMM:
    def __init__(self, n_states: int = 3, n_iter: int = 150, tol: float = 1e-6, n_init: int = 3, seed: int = 0):
        self.K = n_states
        self.n_iter = n_iter
        self.tol = tol
        self.n_init = n_init
        self.seed = seed
        self.params: HMMParams | None = None

    # -- core recursions ------------------------------------------------
    def _emissions(self, x, mu, var):
        B = norm.pdf(x[:, None], loc=mu[None, :], scale=np.sqrt(var)[None, :])
        return np.maximum(B, 1e-300)

    def _forward(self, B, pi, A):
        """Scaled forward pass. alpha_t ∝ (pi·B_0)·M_1⋯M_t with M_t = A·diag(B_t): the prefix products are
        computed with a parallel scan (log2 T batched K×K products) instead of a T-step Python loop.
        Matches the step-by-step recursion to ~1e-12 relative (see tests)."""
        T, K = B.shape
        alpha = np.empty((T, K))
        c = np.empty(T)
        a0 = pi * B[0]
        c[0] = a0.sum()
        alpha[0] = a0 / c[0]
        if T == 1:
            return alpha, c
        P, logs = _prefix_products(A[None, :, :] * B[1:, None, :])
        v = alpha[0] @ P
        s = v.sum(axis=1)
        alpha[1:] = v / s[:, None]
        L = np.log(s) + logs                                  # log of c_1 ⋯ c_t
        c[1:] = np.exp(np.diff(L, prepend=0.0))
        return alpha, c

    def _backward(self, B, A, c):
        """Scaled backward pass: beta_t = M_{t+1}⋯M_{T−1}·1 / (c_{t+1}⋯c_{T−1}), with the suffix products
        computed as prefix products of the reversed, transposed sequence."""
        T, K = B.shape
        beta = np.empty((T, K))
        beta[-1] = 1.0
        if T == 1:
            return beta
        M = A[None, :, :] * B[1:, None, :]
        P, logs = _prefix_products(np.transpose(M[::-1], (0, 2, 1)))
        v = P.sum(axis=1)
        suffix_logc = np.cumsum(np.log(c)[::-1])[:-1]
        beta[:-1][::-1] = np.exp(np.log(v) + logs[:, None] - suffix_logc[:, None])
        return beta

    # step-by-step recursions, kept as the reference the scan is tested against
    def _forward_loop(self, B, pi, A):
        T, K = B.shape
        alpha = np.empty((T, K))
        c = np.empty(T)
        a = pi * B[0]
        c[0] = a.sum()
        alpha[0] = a / c[0]
        for t in range(1, T):
            a = (alpha[t - 1] @ A) * B[t]
            c[t] = a.sum()
            alpha[t] = a / c[t]
        return alpha, c

    def _backward_loop(self, B, A, c):
        T, K = B.shape
        beta = np.empty((T, K))
        beta[-1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
        return beta

    def _em(self, x, p: HMMParams) -> HMMParams:
        floor = 1e-4 * np.var(x)
        prev = -np.inf
        pi, A, mu, var = p.pi.copy(), p.A.copy(), p.mu.copy(), p.var.copy()
        ll = -np.inf
        for _ in range(self.n_iter):
            B = self._emissions(x, mu, var)
            alpha, c = self._forward(B, pi, A)
            beta = self._backward(B, A, c)
            ll = float(np.log(c).sum())
            gamma = alpha * beta
            gamma /= gamma.sum(axis=1, keepdims=True)
            xi = (alpha[:-1, :, None] * A[None, :, :] * (B[1:] * beta[1:])[:, None, :]) / c[1:, None, None]
            pi = gamma[0]
            A = xi.sum(axis=0)
            A /= A.sum(axis=1, keepdims=True)
            w = gamma.sum(axis=0)
            mu = (gamma * x[:, None]).sum(axis=0) / w
            var = np.maximum((gamma * (x[:, None] - mu) ** 2).sum(axis=0) / w, floor)
            if ll - prev < self.tol * max(1.0, abs(ll)):
                break
            prev = ll
        return HMMParams(pi=pi, A=A, mu=mu, var=var, loglik=ll)

    def fit(self, x, warm_start: HMMParams | None = None) -> "GaussianHMM":
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        rng = np.random.default_rng(self.seed)
        K = self.K
        v = np.var(x)
        cands = []
        if warm_start is not None:
            cands.append(warm_start)
        for i in range(self.n_init if warm_start is None else 0):
            scales = np.sort(rng.uniform(0.3, 3.0, K)) if i else np.geomspace(0.4, 2.5, K)
            mu0 = np.quantile(x, np.linspace(0.3, 0.7, K)) * (1 + 0.1 * rng.standard_normal(K))
            A0 = np.full((K, K), 0.05 / max(K - 1, 1))
            np.fill_diagonal(A0, 0.95)
            cands.append(HMMParams(pi=np.full(K, 1.0 / K), A=A0, mu=mu0, var=v * scales))
        best = None
        for c in cands:
            p = self._em(x, c)
            if best is None or p.loglik > best.loglik:
                best = p
        order = np.argsort(best.var)
        best = HMMParams(pi=best.pi[order], A=best.A[np.ix_(order, order)], mu=best.mu[order],
                         var=best.var[order], loglik=best.loglik)
        self.params = best
        return self

    # -- inference ------------------------------------------------------
    def filter(self, x) -> np.ndarray:
        p = self.params
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        B = self._emissions(x, p.mu, p.var)
        alpha, _ = self._forward(B, p.pi, p.A)
        return alpha

    def viterbi(self, x) -> np.ndarray:
        p = self.params
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        logB = np.log(self._emissions(x, p.mu, p.var))
        logA = np.log(np.maximum(p.A, 1e-300))
        T, K = logB.shape
        delta = np.log(np.maximum(p.pi, 1e-300)) + logB[0]
        psi = np.zeros((T, K), dtype=int)
        for t in range(1, T):
            m = delta[:, None] + logA
            psi[t] = m.argmax(axis=0)
            delta = m.max(axis=0) + logB[t]
        path = np.empty(T, dtype=int)
        path[-1] = int(delta.argmax())
        for t in range(T - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]
        return path

    def predict_next(self, x, steps: int = 1, filtered: np.ndarray | None = None) -> dict:
        """Regime probabilities and return moments `steps` sessions ahead. Pass `filtered` (from an
        earlier call on the same data) to skip re-running the filter."""
        p = self.params
        filt = self.filter(x)[-1] if filtered is None else filtered
        nxt = filt @ np.linalg.matrix_power(p.A, steps)
        mean = float(nxt @ p.mu)
        second = float(nxt @ (p.var + p.mu ** 2))
        sd = float(np.sqrt(max(second - mean ** 2, 1e-12)))
        p_up = float(nxt @ norm.cdf(p.mu / np.sqrt(p.var)))
        return {"filtered": filt, "next_probs": nxt, "mean": mean, "sd": sd, "p_up": p_up}

    def labels(self) -> list[str]:
        p = self.params
        K = self.K
        names = []
        for k in range(K):
            vol_word = "Calm" if k == 0 else ("Stressed" if k == K - 1 else "Normal")
            drift = p.mu[k] / np.sqrt(p.var[k])
            trend = "bullish" if drift > 0.05 else ("bearish" if drift < -0.05 else "sideways")
            names.append(f"{vol_word} / {trend}")
        return names

    def summary(self, x) -> dict:
        p = self.params
        pred = self.predict_next(x)
        return {
            "labels": self.labels(),
            "mean_daily": p.mu.tolist(),
            "vol_annual": (np.sqrt(p.var) * np.sqrt(252)).tolist(),
            "transition_matrix": p.A.tolist(),
            "expected_duration_days": (1.0 / np.maximum(1 - np.diag(p.A), 1e-9)).tolist(),
            "current_probs": pred["filtered"].tolist(),
            "next_probs": pred["next_probs"].tolist(),
            "current_regime": int(np.argmax(pred["filtered"])),
            "loglik": p.loglik,
        }
