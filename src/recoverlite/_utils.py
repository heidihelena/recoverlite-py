"""Monte Carlo standard errors and small shared helpers."""

from __future__ import annotations

import math

import numpy as np


def mcse_prop(p: float, n: int) -> float:
    """Binomial MCSE: sqrt(p (1 - p) / n)."""
    if n < 1 or p is None or math.isnan(p):
        return float("nan")
    return math.sqrt(p * (1.0 - p) / n)


def wilson_upper(x: float, n: int, conf: float = 0.95) -> float:
    """One-sided Wilson score upper bound for a proportion x / n.

    Used for zero-count conditional diagnosands (e.g. Type S = 0): the
    point estimate is 0 but the run has not ruled out a rate up to this
    bound, so the verdict checks the threshold against the bound, not the
    point estimate (protocol section 2.4; technical comment C). For x = 0
    this reduces to z**2 / (n + z**2).
    """
    if n is None or n < 1:
        return float("nan")
    from scipy import stats
    z = float(stats.norm.ppf(conf))
    phat = x / n
    centre = phat + z ** 2 / (2 * n)
    halfwidth = z * math.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2))
    return (centre + halfwidth) / (1 + z ** 2 / n)


def mcse_mean(x: np.ndarray) -> float:
    """MCSE of a mean: sd / sqrt(n) over finite values."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return float("nan")
    return float(np.std(x, ddof=1) / math.sqrt(x.size))


def mcse_boot(stat_fun, n_included: int, rng: np.random.Generator,
              B: int = 500) -> float:
    """Nonparametric bootstrap MCSE for conditional diagnosands.

    Resamples the included simulations and recomputes the significance
    conditioning within each resample, so the uncertainty of the
    conditioning itself is propagated.
    """
    vals = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n_included, size=n_included)
        vals[b] = stat_fun(idx)
    vals = vals[np.isfinite(vals)]
    if vals.size < 2:
        return float("nan")
    return float(np.std(vals, ddof=1))


#: Fraction of the original estimate a replication must retain to count
#: as a meaningful replication (protocol convention, not a threshold).
REPLICATION_RETAIN = 0.5


def replication_yield(est: np.ndarray, sig: np.ndarray,
                      retain: float = REPLICATION_RETAIN) -> dict:
    """Same-design replication yield, conditional on a significant original.

    Treats every ordered pair (i, j), i != j, of included simulations as
    an (original, replication) pair drawn independently from the same
    scenario. Among pairs whose original is significant, the yield is
    the share in which the replication is (a) significant, (b) in the
    direction of the *original estimate*, and (c) retains at least
    ``retain`` of the original estimate's magnitude.

    The estimator is the ratio of a two-sample-kernel U-statistic to the
    significance rate, computed exactly over all pairs in O(n log n).
    Its MCSE comes from the influence function (Hoeffding projection),
    so it is deterministic and consumes no random numbers.

    Returns ``value``, ``mcse``, ``sig_only`` (criteria a and b only) and
    ``n_sig`` (contributing originals).
    """
    if not 0.0 < retain <= 1.0:
        raise ValueError("`retain` must be in (0, 1]")
    est = np.asarray(est, dtype=float)
    sig = np.asarray(sig, dtype=bool)
    n = est.size
    n_sig = int(sig.sum())
    nan = float("nan")
    if n < 2 or n_sig < 1:
        return {"value": nan, "mcse": nan, "sig_only": nan, "n_sig": n_sig}

    succ = np.zeros(n)      # i as original: successful replications j
    as_rep = np.zeros(n)    # i as replication: originals k it confirms
    same = np.zeros(n)      # i as original: significant same-sign j
    for sgn in (1.0, -1.0):
        m = sig & (np.sign(est) == sgn)
        k = int(m.sum())
        if k == 0:
            continue
        a = np.abs(est[m])
        srt = np.sort(a)
        # the pair (i, i) always satisfies the criterion: subtract it
        succ[m] = k - np.searchsorted(srt, retain * a, side="left") - 1
        as_rep[m] = np.searchsorted(srt, a / retain, side="right") - 1
        same[m] = k - 1
    denom = (n - 1) * n_sig
    value = float(succ.sum() / denom)
    sig_only = float(same.sum() / denom)

    p = n_sig / n
    u = succ.sum() / (n * (n - 1))
    infl = ((succ + as_rep) / (n - 1) - 2 * u) / p - (u / p ** 2) * (sig - p)
    mcse = float(np.std(infl, ddof=1) / math.sqrt(n))
    return {"value": value, "mcse": mcse, "sig_only": sig_only,
            "n_sig": n_sig}
