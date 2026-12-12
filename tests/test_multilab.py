"""Multi-laboratory data strategy: known-truth checks.

With balanced 1:1 randomization within L laboratories of m per arm,
unit within-laboratory SD, and between-laboratory effect SD tau, the
pooled contrast has variance tau^2 / L + 2 / (m L), while the pooled
OLS standard error only sees 2 / (m L). The laboratory-level t test is
exact: the within-laboratory contrasts are iid normal.
"""

import math

import numpy as np
import pytest
from scipy import stats

import recoverlite as rl
from recoverlite.scenarios import build_scenarios, scenario_params
from recoverlite.simulate import run_scenario


def design(n_labs, m, tau, estimator="linear_model", **kw):
    return rl.declare_recovery(
        target=rl.target_estimand("mean effect over laboratories", "SMD",
                                  sesoi=1.0),
        data_strategy=rl.multilab_trial(n_labs, m, effect_sd=tau,
                                        baseline_outcome_cor=0.0, **kw),
        answer_strategy=rl.planned_analysis(estimator,
                                            "y_observed ~ treatment"))


def run(d, sims, seed, **ov):
    params = scenario_params(d, {"effect": 1.0, **ov})
    return run_scenario(d, params, sims, np.random.default_rng(seed))


def pooled_coverage(L, m, tau):
    se2 = 2.0 / (m * L)
    crit = stats.t.ppf(0.975, 2 * m * L - 2)
    return 2 * stats.norm.cdf(crit * math.sqrt(se2 / (tau ** 2 / L + se2))) - 1


def test_constructor_validation_and_omissions():
    with pytest.raises(ValueError):
        rl.multilab_trial(0, 5, 0.3)
    with pytest.raises(ValueError):
        rl.multilab_trial(2, 5, 0.3, effect_sd_pessimistic=0.1)
    with pytest.raises(ValueError):          # lab-level test needs >= 2 labs
        design(1, 10, 0.3, "lab_effect_ttest")
    with pytest.raises(ValueError):          # ... and a multilab strategy
        rl.declare_recovery(
            target=rl.target_estimand("x", "SMD", sesoi=0.4),
            data_strategy=rl.two_arm_trial(20),
            answer_strategy=rl.planned_analysis("lab_effect_ttest",
                                                "y_observed ~ treatment"))
    d = design(1, 10, 0.3)
    assert any("pooled estimator" in om for om in d.omissions)
    two_arm = rl.declare_recovery(
        target=rl.target_estimand("x", "SMD", sesoi=0.4),
        data_strategy=rl.two_arm_trial(20),
        answer_strategy=rl.planned_analysis("linear_model",
                                            "y_observed ~ treatment"))
    assert any("Between-laboratory variation" in om
               for om in two_arm.omissions)


def test_pessimistic_row_perturbs_effect_sd_only():
    d = design(4, 6, 0.3, "lab_effect_ttest", effect_sd_pessimistic=0.6)
    scs, tiers = build_scenarios(d)
    assert scs["target_declared"].params["effect_sd"] == 0.3
    assert scs["target_pessimistic"].params["effect_sd"] == 0.6
    assert scs["target_pessimistic"].params["effect"] == 1.0
    default = build_scenarios(design(4, 6, 0.3, "lab_effect_ttest"))[0]
    assert default["null_pessimistic"].params["effect_sd"] == \
        pytest.approx(0.4)


@pytest.mark.parametrize("L,m,tau", [(1, 12, 0.5), (1, 48, 0.5),
                                     (4, 6, 0.5), (1, 12, 0.0)])
def test_pooled_estimator_matches_closed_form(L, m, tau):
    sim = run(design(L, m, tau), 4000, 7)
    est = sim["estimate"]
    var_true = tau ** 2 / L + 2.0 / (m * L)
    assert est.mean() == pytest.approx(1.0, abs=4 * math.sqrt(var_true / 4000))
    assert est.var(ddof=1) == pytest.approx(var_true, rel=0.12)
    cov = sim["covered"].mean()
    expect = pooled_coverage(L, m, tau)
    assert abs(cov - expect) < 4 * math.sqrt(expect * (1 - expect) / 4000) \
        + 0.01


def test_more_units_in_one_lab_lowers_coverage():
    small = run(design(1, 12, 0.5), 3000, 1)["covered"].mean()
    large = run(design(1, 96, 0.5), 3000, 2)["covered"].mean()
    assert large < small - 0.15


@pytest.mark.parametrize("L,m,tau,lab_sd", [(4, 6, 0.5, 0.0),
                                            (6, 4, 0.8, 1.0)])
def test_lab_level_ttest_is_calibrated(L, m, tau, lab_sd):
    d = design(L, m, tau, "lab_effect_ttest", lab_sd=lab_sd)
    sim = run(d, 4000, 11)
    cov = sim["covered"].mean()
    assert abs(cov - 0.95) < 4 * math.sqrt(0.95 * 0.05 / 4000)
    null = run(d, 4000, 12, effect=0.0)
    assert abs(null["sig"].mean() - 0.05) < 4 * math.sqrt(0.05 * 0.95 / 4000)
    assert not sim["fatal"].any()


def test_single_lab_fails_and_multilab_does_not_on_coverage():
    one = rl.recovery_test(design(1, 24, 0.5), sims=600, seed=3)
    v1 = rl.verdict(one)
    assert v1.verdict == "FAIL"
    cov1 = one.runs["target_declared"]["diagnosands"]["rows"]["coverage"]
    assert cov1.value < 0.80
    multi = rl.recovery_test(design(6, 4, 0.5, "lab_effect_ttest"),
                             sims=600, seed=3)
    cov6 = multi.runs["target_declared"]["diagnosands"]["rows"]["coverage"]
    assert cov6.value > 0.92
    assert "laborator" in rl.report(multi).lower()


def test_effect_sd_fragility_curve():
    rows = rl.nuisance_fragility(design(1, 12, 0.2), "effect_sd",
                                 [0.0, 0.5, 1.0], sims=400, seed=5)
    cov = [r["coverage"] for r in rows]
    assert cov[0] > cov[1] > cov[2]
    with pytest.raises(ValueError):
        rl.nuisance_fragility(
            rl.declare_recovery(
                target=rl.target_estimand("x", "SMD", sesoi=0.4),
                data_strategy=rl.two_arm_trial(20),
                answer_strategy=rl.planned_analysis(
                    "linear_model", "y_observed ~ treatment")),
            "effect_sd", [0.1], sims=50)
