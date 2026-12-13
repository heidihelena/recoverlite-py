"""Replication yield: exact pair counting, agreement with the closed-form
value for a normal estimator, and a calibrated influence-function MCSE."""

import math

import numpy as np
import pytest
from scipy import integrate, stats

from recoverlite._utils import replication_yield

CRIT = float(stats.norm.ppf(0.975))


def brute(est, sig, retain=0.5):
    n, num = len(est), 0
    for i in np.flatnonzero(sig):
        for j in np.flatnonzero(sig):
            if (i != j and np.sign(est[i]) == np.sign(est[j])
                    and abs(est[j]) >= retain * abs(est[i])):
                num += 1
    return num / ((n - 1) * sig.sum())


def truth(theta, retain=0.5):
    """est ~ N(theta, 1), two-sided z-test at alpha = .05."""
    def f(x):
        inner = (stats.norm.sf(max(CRIT, retain * x) - theta) if x > 0
                 else stats.norm.cdf(min(-CRIT, retain * x) - theta))
        return stats.norm.pdf(x - theta) * inner
    num = (integrate.quad(f, CRIT, np.inf)[0]
           + integrate.quad(f, -np.inf, -CRIT)[0])
    return num / (stats.norm.sf(CRIT - theta) + stats.norm.cdf(-CRIT - theta))


@pytest.mark.parametrize("retain", [0.5, 0.8, 1.0])
def test_equals_brute_force_pair_counting(retain):
    rng = np.random.default_rng(11)
    est = rng.normal(1.5, 1.0, 250)
    sig = np.abs(est) > CRIT
    ry = replication_yield(est, sig, retain)
    assert ry["value"] == pytest.approx(brute(est, sig, retain), abs=1e-12)
    assert ry["sig_only"] >= ry["value"]


@pytest.mark.parametrize("theta", [0.5, 2.0, 2.8, 4.0])
def test_recovers_closed_form_with_calibrated_mcse(theta):
    rng = np.random.default_rng(12)
    vals, mcses = [], []
    for _ in range(200):
        est = rng.normal(theta, 1.0, 2000)
        ry = replication_yield(est, np.abs(est) > CRIT)
        vals.append(ry["value"])
        mcses.append(ry["mcse"])
    sd = np.std(vals, ddof=1)
    assert abs(np.mean(vals) - truth(theta)) < 4 * sd / math.sqrt(200) + 2e-3
    assert np.mean(mcses) / sd == pytest.approx(1.0, abs=0.2)


def test_consumes_no_random_numbers_and_is_deterministic():
    rng = np.random.default_rng(3)
    est = rng.normal(2.0, 1.0, 500)
    sig = np.abs(est) > CRIT
    assert replication_yield(est, sig) == replication_yield(est, sig)


def test_empty_and_degenerate_input():
    ry = replication_yield(np.array([0.1, 0.2, -0.1]), np.zeros(3, bool))
    assert math.isnan(ry["value"]) and ry["n_sig"] == 0
    one = replication_yield(np.array([3.0, 0.1, 0.2]),
                            np.array([True, False, False]))
    assert one["value"] == 0.0
    with pytest.raises(ValueError):
        replication_yield(np.array([1.0, 2.0]), np.array([True, True]), 0.0)
