"""Quant core: option pricing, volatility models, regime models and the session Monte Carlo."""
import math

import numpy as np
import pytest

from nifty_engine.quant.black_scholes import (black76_price, bs_greeks, bs_price, forward_price, implied_vol,
                                              prob_itm)
from nifty_engine.quant.markov import GaussianHMM, ReturnMarkovChain
from nifty_engine.quant.monte_carlo import (SessionSpec, mc_european_price, simulate_sessions,
                                            touch_probabilities)
from nifty_engine.quant.volatility import _garch_filter, fit_gjr_garch, garch_forecast

S, K, T, R, Q, VOL = 25_000.0, 25_200.0, 30 / 365, 0.065, 0.012, 0.15


# ── Black-Scholes ───────────────────────────────────────────────────────────

def test_put_call_parity():
    c = bs_price(S, K, T, R, VOL, Q, "call")
    p = bs_price(S, K, T, R, VOL, Q, "put")
    assert c - p == pytest.approx(S * math.exp(-Q * T) - K * math.exp(-R * T), abs=1e-8)


def test_known_value():
    # Hull's textbook example: S=42, K=40, r=10%, sigma=20%, T=0.5 -> call 4.76, put 0.81
    assert bs_price(42, 40, 0.5, 0.10, 0.20, 0.0, "call") == pytest.approx(4.76, abs=0.01)
    assert bs_price(42, 40, 0.5, 0.10, 0.20, 0.0, "put") == pytest.approx(0.81, abs=0.01)


def test_black76_matches_bsm_on_forward():
    F = forward_price(S, T, R, Q)
    assert black76_price(F, K, T, R, VOL, "call") == pytest.approx(bs_price(S, K, T, R, VOL, Q, "call"), rel=1e-10)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    g = bs_greeks(S, K, T, R, VOL, Q, kind)
    h = 1.0
    up, dn = bs_price(S + h, K, T, R, VOL, Q, kind), bs_price(S - h, K, T, R, VOL, Q, kind)
    mid = bs_price(S, K, T, R, VOL, Q, kind)
    assert g["delta"] == pytest.approx((up - dn) / (2 * h), rel=1e-4)
    assert g["gamma"] == pytest.approx((up - 2 * mid + dn) / h ** 2, rel=1e-3)
    dv = 1e-4
    vega_fd = (bs_price(S, K, T, R, VOL + dv, Q, kind) - bs_price(S, K, T, R, VOL - dv, Q, kind)) / (2 * dv) / 100
    assert g["vega"] == pytest.approx(vega_fd, rel=1e-4)
    dt_ = 1 / 365
    theta_fd = bs_price(S, K, T - dt_, R, VOL, Q, kind) - mid
    assert g["theta"] == pytest.approx(theta_fd, rel=2e-2)


@pytest.mark.parametrize("kind,strike", [("call", 24_000), ("call", 26_000), ("put", 24_000), ("put", 25_000)])
def test_implied_vol_round_trip(kind, strike):
    price = bs_price(S, strike, T, R, 0.23, Q, kind)
    assert implied_vol(price, S, strike, T, R, Q, kind) == pytest.approx(0.23, abs=1e-6)


def test_implied_vol_rejects_price_below_intrinsic():
    iv = implied_vol(1.0, S, 24_000, T, R, Q, "call")   # intrinsic is about 1,000 points
    assert not np.isfinite(iv)


def test_monte_carlo_agrees_with_black_scholes():
    mc, se = mc_european_price(S, K, T, R, VOL, Q, "call", n_paths=400_000)
    assert abs(mc - bs_price(S, K, T, R, VOL, Q, "call")) < 4 * se


def test_prob_itm_is_n_d2_under_risk_neutral_drift():
    p = prob_itm(S, K, T, VOL, mu=None, r=R, q=Q, kind="call")
    d2 = (math.log(S / K) + (R - Q - 0.5 * VOL ** 2) * T) / (VOL * math.sqrt(T))
    from scipy.stats import norm
    assert float(p) == pytest.approx(norm.cdf(d2), abs=1e-9)


# ── GARCH ───────────────────────────────────────────────────────────────────

def _simulate_gjr(n, omega, alpha, gamma, beta, nu, seed):
    rng = np.random.default_rng(seed)
    z = rng.standard_t(nu, n) / math.sqrt(nu / (nu - 2))
    s2 = omega / (1 - alpha - 0.5 * gamma - beta)
    r = np.empty(n)
    e_prev = 0.0
    for t in range(n):
        s2 = omega + (alpha + gamma * (e_prev < 0)) * e_prev ** 2 + beta * s2 if t else s2
        r[t] = math.sqrt(s2) * z[t]
        e_prev = r[t]
    return r / 100.0     # fitted on percent returns internally


def test_gjr_garch_recovers_parameters():
    r = _simulate_gjr(6000, omega=0.02, alpha=0.04, gamma=0.10, beta=0.88, nu=7.0, seed=11)
    g = fit_gjr_garch(r)
    assert g.converged
    assert g.persistence == pytest.approx(0.04 + 0.05 + 0.88, abs=0.03)
    assert g.gamma == pytest.approx(0.10, abs=0.05)
    assert g.beta == pytest.approx(0.88, abs=0.05)
    assert 4.5 < g.nu < 12


def test_garch_forecast_reverts_to_unconditional_level():
    r = _simulate_gjr(4000, omega=0.02, alpha=0.05, gamma=0.08, beta=0.88, nu=8.0, seed=3)
    g = fit_gjr_garch(r)
    f = np.asarray(garch_forecast(g, r, horizon=400))
    daily_unc = g.unconditional_vol / math.sqrt(252)
    assert f[-1] == pytest.approx(daily_unc, rel=0.08)


def test_garch_filter_is_causal():
    eps = np.random.default_rng(0).standard_normal(50)
    s2 = _garch_filter(eps, 0.02, 0.05, 0.1, 0.85, 1.0)
    eps2 = eps.copy()
    eps2[30:] *= 10       # changing the future must not change the past
    s2b = _garch_filter(eps2, 0.02, 0.05, 0.1, 0.85, 1.0)
    assert np.allclose(s2[:31], s2b[:31])


# ── Markov / HMM ────────────────────────────────────────────────────────────

def test_markov_chain_recovers_transition_structure():
    rng = np.random.default_rng(5)
    # doubly stochastic, so the three states are equally frequent and the chain's tercile buckets match them
    P = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7]])
    means = np.array([-1.5, 0.0, 1.5])
    s = [1]
    for _ in range(20_000):
        s.append(rng.choice(3, p=P[s[-1]]))
    z = means[np.array(s)] + 0.2 * rng.standard_normal(len(s))
    mc = ReturnMarkovChain(n_states=3, alpha=0.0).fit(z)
    assert np.allclose(mc.P, P, atol=0.03)
    assert mc.p_value < 1e-6
    assert np.allclose(mc.P.sum(axis=1), 1.0)
    assert mc.stationary.sum() == pytest.approx(1.0)


def test_markov_iid_data_is_not_significant():
    z = np.random.default_rng(9).standard_normal(5000)
    mc = ReturnMarkovChain(n_states=5).fit(z)
    assert mc.p_value > 0.01
    # with no dependence, every row's next-day P(up) sits near the base rate
    nxt = mc.P @ mc.state_up
    assert np.all(np.abs(nxt - mc.base_up) < 0.05)
    assert "next_p_up_by_state" in mc.summary()


def test_hmm_separates_volatility_regimes():
    rng = np.random.default_rng(1)
    calm = rng.normal(0.0005, 0.006, 800)
    wild = rng.normal(-0.001, 0.025, 300)
    x = np.concatenate([calm, wild, calm[:400]])
    h = GaussianHMM(n_states=2, seed=0).fit(x)
    path = h.viterbi(x)
    # the high-variance block should be decoded as a different state from the calm blocks
    assert np.bincount(path[850:1050]).argmax() != np.bincount(path[100:700]).argmax()
    post = h.filter(x)
    assert np.allclose(post.sum(axis=1), 1.0)


# ── Session Monte Carlo ─────────────────────────────────────────────────────

def test_session_mc_matches_requested_moments():
    mu, sig = 0.0004, 0.009
    out = simulate_sessions(25_000, [SessionSpec(mu=mu, sigma=sig, gap_share=0.3)], n_paths=60_000, seed=1)[0]
    lr = np.log(out["close"] / 25_000)
    assert lr.mean() == pytest.approx(mu, abs=3 * sig / math.sqrt(60_000))
    assert lr.std() == pytest.approx(sig, rel=0.03)
    assert np.all(out["high"] >= np.maximum(out["open"], out["close"]) - 1e-9)
    assert np.all(out["low"] <= np.minimum(out["open"], out["close"]) + 1e-9)


def test_live_session_respects_known_open_high_low_and_shrinks():
    spec = SessionSpec(mu=0.0, sigma=0.01, gap_share=0.3, known_open=25_100, known_high=25_180,
                       known_low=25_020, current_price=25_150, frac_remaining=0.25)
    out = simulate_sessions(25_000, [spec], n_paths=40_000, seed=2)[0]
    assert np.all(out["open"] == 25_100)
    assert np.all(out["high"] >= 25_180) and np.all(out["low"] <= 25_020)
    lr = np.log(out["close"] / 25_150)
    # only a quarter of the intraday variance remains: sigma·sqrt(0.7·0.25)
    assert lr.std() == pytest.approx(0.01 * math.sqrt(0.7 * 0.25), rel=0.05)
    assert np.median(out["close"]) == pytest.approx(25_150, rel=5e-4)


def test_touch_probabilities_are_monotone_in_distance():
    out = simulate_sessions(25_000, [SessionSpec(mu=0.0, sigma=0.01)], n_paths=30_000, seed=4)[0]
    rows = touch_probabilities(out["high"], out["low"], out["close"],
                               {"near": 25_100, "far": 25_400, "below": 24_800}, 25_000)
    p = {r["level"]: r for r in rows}
    assert p["near"]["p_touch"] > p["far"]["p_touch"]
    for r in rows:
        assert r["p_touch"] >= r["p_close_beyond"]
