"""The parallel-scan HMM recursions must match the step-by-step ones."""
import numpy as np
import pytest

from nifty_engine.quant.markov import GaussianHMM


@pytest.mark.parametrize("T", [1, 2, 3, 7, 64, 251, 1500])
def test_scan_matches_loop(T):
    rng = np.random.default_rng(T)
    h = GaussianHMM(3)
    x = rng.standard_normal(T) * 0.01
    if T > 4:
        x[T // 2] = 0.09                              # a crash day: tiny emission probabilities
    A = rng.dirichlet(np.ones(3) * 0.5, 3) * 0.3 + np.eye(3) * 0.7
    pi = rng.dirichlet(np.ones(3))
    B = h._emissions(x, np.array([5e-4, 0.0, -1e-3]), np.array([0.5, 1.0, 3.0]) * 1e-4)
    a1, c1 = h._forward_loop(B, pi, A)
    a2, c2 = h._forward(B, pi, A)
    assert np.allclose(a1, a2, rtol=0, atol=1e-12)
    assert np.allclose(c1, c2, rtol=1e-10, atol=0)
    assert abs(np.log(c1).sum() - np.log(c2).sum()) < 1e-9
    b1 = h._backward_loop(B, A, c1)
    b2 = h._backward(B, A, c2)
    assert np.allclose(b1, b2, rtol=1e-9, atol=0)


def test_fit_and_reused_filter_give_same_forecast():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(5e-4, 0.007, 600), rng.normal(-1e-3, 0.02, 200), rng.normal(5e-4, 0.008, 400)])
    h = GaussianHMM(3, seed=0).fit(x)
    assert np.argmax(h.params.var) == 2 and h.params.var[2] > 3 * h.params.var[0]
    one = h.predict_next(x[-251:])
    two = h.predict_next(x[-251:], steps=2)
    two_reused = h.predict_next(None, steps=2, filtered=one["filtered"])
    for k in two:
        assert np.allclose(two[k], two_reused[k], rtol=0, atol=0), k
