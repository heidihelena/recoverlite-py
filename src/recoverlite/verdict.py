"""The PASS/RISK/FAIL verdict rule (protocol Step 5).

PASS: all required thresholds met under all scenario rows the selected
profile requires, every margin > mcse_margin MCSEs, and the reference
analysis attains its nominal properties on ideal data. RISK: pessimistic-
only failure, any margin within mcse_margin MCSEs, an unstable required
conditional diagnosand, missing required rows, or a reference-calibration
deviation (which caps PASS at RISK). FAIL: any required
threshold fails under a declared-nuisance row. The verdict is a decision
convention, not a validity classification, and the full report always
travels with it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .thresholds import Thresholds, recovery_thresholds


@dataclass
class Criterion:
    criterion: str
    value: float
    mcse: float
    requirement: str
    margin: float
    passed: bool | None
    stable: bool
    unstable: bool
    n_contributing: int
    note: str = ""


@dataclass
class Verdict:
    verdict: str
    binding: str | None
    evaluations: dict
    smallest_margin: str | None
    verdict_strict: str | None
    verdict_lenient: str | None
    thresholds: Thresholds
    notes: tuple[str, ...] = ()
    provenance: tuple[str, ...] = ()

    def __str__(self):
        # The label never prints bare: provenance is part of __str__, so
        # "recoverlite says PASS" cannot be quoted without what it is
        # conditional on. Structural, not documentation.
        lines = [f"Recovery-test verdict: {self.verdict} "
                 f"(profile '{self.thresholds.profile}')"]
        if self.verdict_strict is not None:
            agree = len({self.verdict_strict, self.verdict,
                         self.verdict_lenient}) == 1
            lines.append(
                f"Under shipped profiles: strict {self.verdict_strict} | "
                f"default-family {self.verdict} | lenient "
                f"{self.verdict_lenient}"
                + ("" if agree else
                   "  <- profile disagreement is itself a finding"))
        if self.binding:
            lines.append(f"Binding failure mode: {self.binding}")
        if self.smallest_margin:
            lines.append(f"Smallest signed margin: {self.smallest_margin}")
        if self.provenance:
            lines.append("Conditional on:")
            lines += ["  " + p for p in self.provenance]
        lines.append("The verdict is a decision convention, not a validity "
                     "classification; the full report() must travel with it.")
        return "\n".join(lines)


def evaluate_criteria(diag: dict, row_type: str, thr: Thresholds,
                      alpha: float) -> list[Criterion]:
    rows = diag["rows"]
    estimation = thr.profile == "estimation"
    crits: list[dict] = []

    def g(name):
        return rows[name]

    if not estimation:
        r = g("rejection_rate")
        if row_type == "null":
            lim = thr.null_rejection_mult * alpha
            crits.append(dict(criterion="target_null_rejection", d=r,
                              requirement=f"<= {lim:.4g} "
                                          f"({thr.null_rejection_mult:g} x alpha)",
                              margin=lim - r.value, unstable=False, note=""))
        else:
            crits.append(dict(criterion="power", d=r,
                              requirement=f">= {thr.power:g}",
                              margin=r.value - thr.power,
                              unstable=False, note=""))

    tb = g("target_bias")
    crits.append(dict(criterion="target_bias", d=tb,
                      requirement=f"|value| <= {thr.target_bias:g} Delta",
                      margin=thr.target_bias - abs(tb.value),
                      unstable=False, note=""))

    cov = g("coverage")
    cov_note = ""
    if math.isfinite(cov.value) and cov.value > thr.overcoverage_flag:
        cov_note = (f"overcoverage (> {thr.overcoverage_flag:g}): flagged as "
                    "inefficiency, evaluated through precision, not failure")
    crits.append(dict(criterion="coverage", d=cov,
                      requirement=f">= {thr.coverage:g} (lower bound)",
                      margin=cov.value - thr.coverage,
                      unstable=False, note=cov_note))

    if not estimation and row_type == "target":
        # Type S: for a zero sign-flip count the point estimate is 0 but the
        # run has not ruled out a higher rate, so the threshold is checked
        # against the one-sided Wilson upper bound (section 2.4; tech C).
        ts = g("type_s")
        ts_upper = getattr(ts, "upper", float("nan"))
        use_ts_upper = (math.isfinite(ts.value) and ts.value == 0
                        and math.isfinite(ts_upper))
        ts_check = ts_upper if use_ts_upper else ts.value
        crits.append(dict(
            criterion="type_s", d=ts, requirement=f"<= {thr.type_s:g}",
            margin=thr.type_s - ts_check, unstable=ts.unstable,
            note=(f"threshold checked against one-sided 95% Wilson upper "
                  f"{ts_upper:.4f} (point estimate 0)" if use_ts_upper
                  else "")))
        tm = g("type_m")
        crits.append(dict(criterion="type_m", d=tm,
                          requirement=f"<= {thr.type_m:g}",
                          margin=thr.type_m - tm.value,
                          unstable=tm.unstable, note=""))

    if estimation:
        d = g("estimand_drift")
        crits.append(dict(criterion="estimand_drift", d=d,
                          requirement=f"|value| <= {thr.drift:g} Delta",
                          margin=thr.drift - abs(d.value),
                          unstable=False, note=""))
        if thr.max_width is not None:
            d = g("precision")
            crits.append(dict(criterion="precision", d=d,
                              requirement="mean width <= declared max "
                                          f"{thr.max_width:g}",
                              margin=thr.max_width - d.value,
                              unstable=False, note=""))

    mfd = g("model_failure")
    crits.append(dict(criterion="model_failure", d=mfd,
                      requirement=f"<= {thr.model_failure:g} (counted classes)",
                      margin=thr.model_failure - mfd.value,
                      unstable=False, note=""))

    out = []
    for c in crits:
        d = c["d"]
        unstable = c["unstable"] or not math.isfinite(d.value)
        passed = None if unstable else c["margin"] >= 0
        stable = (not unstable and math.isfinite(d.mcse)
                  and c["margin"] > thr.mcse_margin * d.mcse)
        out.append(Criterion(criterion=c["criterion"], value=d.value,
                             mcse=d.mcse, requirement=c["requirement"],
                             margin=c["margin"], passed=passed,
                             stable=stable, unstable=unstable,
                             n_contributing=d.n_contributing,
                             note=c["note"]))
    return out


def _verdict_under(result, thr: Thresholds) -> dict:
    estimation = thr.profile == "estimation"
    runs = {nm: r for nm, r in result.runs.items()
            if r["scenario"].counts_for != "informational"
            and (not estimation or r["scenario"].row_type == "target")}
    required = (["target_declared", "target_pessimistic"] if estimation else
                ["null_declared", "null_pessimistic", "target_declared",
                 "target_pessimistic"])
    missing = [nm for nm in required if nm not in runs]

    evaluations = {nm: evaluate_criteria(r["diagnosands"],
                                         r["scenario"].row_type, thr,
                                         result.alpha)
                   for nm, r in runs.items()}

    def pick(counts_for, cond):
        found = []
        for nm, evs in evaluations.items():
            if counts_for and runs[nm]["scenario"].counts_for != counts_for:
                continue
            found += [(nm, c) for c in evs if cond(c)]
        return found

    # A failing margin is STABLE (resolvable at this S) only when its
    # magnitude exceeds mcse_margin MCSEs -- the same band that governs a
    # PASS, applied on the failing side. The stability guard takes
    # precedence in BOTH directions (section 2.4): only a STABLE declared
    # failure yields FAIL; a within-band declared failure is capped at RISK.
    def stable_fail(c):
        return (math.isfinite(c.mcse)
                and (-c.margin) > thr.mcse_margin * c.mcse)

    failed_declared_stable = pick(
        "declared", lambda c: c.passed is False and stable_fail(c))
    failed_declared_within = pick(
        "declared", lambda c: c.passed is False and not stable_fail(c))
    failed_pess = pick("pessimistic", lambda c: c.passed is False)
    narrow = pick(None, lambda c: c.passed is True and not c.stable)
    unstable = pick(None, lambda c: c.unstable)

    all_crit = [(nm, c) for nm, evs in evaluations.items() for c in evs
                if math.isfinite(c.margin)]
    smallest = None
    if all_crit:
        nm, c = min(all_crit, key=lambda t: t[1].margin)
        smallest = (f"{c.criterion} under '{nm}' "
                    f"(signed margin {c.margin:+.4f})")

    if failed_declared_stable:
        v = "FAIL"
        binding = ("Under declared-nuisance rows, " + "; ".join(
            f"{c.criterion} = {c.value:.3g} under '{nm}' violates "
            f"{c.requirement}" for nm, c in failed_declared_stable)
            + f" (each margin exceeds {thr.mcse_margin:g} MCSE: a stable "
              "failure).")
    elif failed_declared_within or failed_pess or missing or narrow \
            or unstable:
        v = "RISK"
        parts = []
        if failed_declared_within:
            parts.append(
                "A declared-nuisance threshold is not met, but the margin is "
                f"within {thr.mcse_margin:g} MCSE, so the stability guard caps "
                "the verdict at RISK rather than FAIL (resolve with more sims "
                "or accept as unresolved): " + "; ".join(
                    f"{c.criterion} = {c.value:.3g} under '{nm}' violates "
                    f"{c.requirement}" for nm, c in failed_declared_within))
        if failed_pess:
            parts.append(
                "Thresholds hold under declared-nuisance rows but fail under "
                "pessimistic rows: " + "; ".join(
                    f"{c.criterion} = {c.value:.3g} under '{nm}' violates "
                    f"{c.requirement}" for nm, c in failed_pess))
        if missing:
            parts.append(
                f"Required scenario rows not evaluated: {', '.join(missing)}. "
                f"A PASS requires all rows the '{thr.profile}' profile "
                "requires")
        if narrow or unstable:
            sub = []
            if narrow:
                sub.append("; ".join(
                    f"{c.criterion} margin under '{nm}' is within "
                    f"{thr.mcse_margin:g} MCSE of its threshold"
                    for nm, c in narrow))
            if unstable:
                sub.append("; ".join(
                    f"{c.criterion} under '{nm}' is unstable "
                    f"({c.n_contributing} contributing simulations)"
                    for nm, c in unstable))
            parts.append("Simulation precision is insufficient to confirm a "
                         "PASS: " + ". ".join(sub) + ". Increase `sims`")
        binding = ". ".join(parts) + "."
    else:
        v = "PASS"
        binding = None

    # Reference-analysis calibration gate: if the planned analysis does
    # not attain its nominal properties on IDEAL data, the coverage and
    # bias criteria partly measure DGP-versus-analysis mismatch rather
    # than design behavior, so a PASS is not available.
    ref = getattr(result, "reference", None)
    if ref is not None and ref["status"] != "attained":
        if ref["status"] == "not_estimable":
            msg = ("Reference-analysis calibration not estimable: no "
                   "successful fits on ideal data. Criteria cannot be "
                   "attributed to the design; verdict capped at RISK.")
        else:
            msg = ("Reference-analysis calibration NOT attained on ideal "
                   "data (" + "; ".join(ref["deviations"]) + "). Coverage "
                   "and bias criteria partly measure DGP-versus-analysis "
                   "mismatch, not design behavior; verdict capped at RISK.")
        if v == "PASS":
            v = "RISK"
            binding = msg
        else:
            binding = (binding + " " if binding else "") + msg
    return dict(verdict=v, binding=binding, evaluations=evaluations,
                smallest_margin=smallest)


def _provenance(result) -> tuple[str, ...]:
    """Condensed provenance the verdict cannot be quoted without."""
    from . import __version__
    from .constructors import TwoArmTrial

    thr = result.thresholds
    d = getattr(result, "design", None)
    if d is None:
        return (f"thresholds: '{thr.profile}' [{thr.version}]",
                "design provenance unavailable on this result object")
    ds = d.data_strategy
    a = d.answer_strategy
    if isinstance(ds, TwoArmTrial):
        ds_line = f"two-arm trial, {ds.n_per_arm} per arm"
    elif getattr(ds, "kind", "") == "multilab_trial":
        ds_line = (f"multi-laboratory trial, {ds.n_labs} lab(s) x "
                   f"{ds.n_per_arm_per_lab} per arm, declared "
                   f"between-laboratory effect SD {ds.effect_sd:g}")
    else:
        ds_line = (f"cluster trial, {ds.n_clusters} x {ds.n_per_cluster}, "
                   f"declared ICC {ds.icc:g}")
    return (
        f"estimand: {d.target.estimand} ({d.target.scale}); "
        f"SESOI {d.target.sesoi:g}",
        f"design: {ds_line}; analysis: {a.estimator}, {a.formula}, "
        f"alpha {a.alpha:g}",
        f"thresholds: '{thr.profile}' [{thr.version}]"
        + (f"; DEVIATIONS: {', '.join(thr.modified)}" if thr.modified
           else " (shipped values)"),
        f"computation: {result.sims} sims/row; seed "
        + (str(result.seed) if result.seed is not None
           else "not set (NOT reproducible)")
        + f"; recoverlite-py {__version__}",
    )


def verdict(result) -> Verdict:
    """Apply the verdict rule; recompute under strict and lenient."""
    thr = result.thresholds
    main = _verdict_under(result, thr)
    strict = lenient = None
    if thr.profile != "estimation":
        common = dict(overcoverage_flag=thr.overcoverage_flag,
                      mcse_margin=thr.mcse_margin,
                      min_conditional_n=thr.min_conditional_n,
                      max_width=thr.max_width)
        strict = _verdict_under(result,
                                recovery_thresholds("strict", **common))
        lenient = _verdict_under(result,
                                 recovery_thresholds("lenient", **common))
    return Verdict(verdict=main["verdict"], binding=main["binding"],
                   evaluations=main["evaluations"],
                   smallest_margin=main["smallest_margin"],
                   verdict_strict=None if strict is None
                   else strict["verdict"],
                   verdict_lenient=None if lenient is None
                   else lenient["verdict"],
                   thresholds=thr, provenance=_provenance(result))
