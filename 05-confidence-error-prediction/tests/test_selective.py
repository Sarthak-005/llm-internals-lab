import numpy as np
import pytest

from src.selective import (
    budget_operating_point,
    oracle_risk_coverage,
    risk_at_coverage,
    risk_coverage_curve,
    selective_summary,
)


def test_oracle_and_constant_predictor_identities():
    # 75 correct (0), 25 errors (1) -> 25% base error rate
    y_err = np.array([0] * 75 + [1] * 25, dtype=int)

    # Constant predictor: flat risk = 0.25 everywhere, AURC == 0.25, AUROC == 0.50, AUPRC == 0.25
    const_s = selective_summary(np.full(100, 0.42), y_err)
    assert const_s["base_error_rate"] == pytest.approx(0.25)
    assert const_s["auroc"] == pytest.approx(0.5)
    assert const_s["auprc"] == pytest.approx(0.25)
    assert const_s["aurc"] == pytest.approx(0.25, abs=1e-12)
    assert const_s["risk_at_90"] == pytest.approx(0.25, abs=1e-12)
    assert const_s["risk_at_80"] == pytest.approx(0.25, abs=1e-12)
    assert const_s["cov_at_5pct_risk"] == pytest.approx(0.0)

    # Perfect ranker: 0.0 excess AURC, 0.0 risk at <= 75% coverage, exact oracle coverage at <= 5% risk
    perfect_scores = np.linspace(0.01, 0.99, 100)
    perf_s = selective_summary(perfect_scores, y_err)
    ora = oracle_risk_coverage(y_err)
    assert perf_s["auroc"] == pytest.approx(1.0)
    assert perf_s["auprc"] == pytest.approx(1.0)
    assert perf_s["aurc"] == pytest.approx(ora["aurc"], abs=1e-12)
    assert perf_s["e_aurc"] == pytest.approx(0.0, abs=1e-12)
    assert risk_at_coverage(perfect_scores, y_err, 0.75) == pytest.approx(0.0, abs=1e-12)

    # At <= 5% risk with 75 correct items, max k satisfies (k - 75)/k <= 0.05 -> k = floor(75 / 0.95) = 78
    op5 = budget_operating_point(perfect_scores, y_err, max_risk=0.05, min_coverage=0.05)
    assert op5["answered"] == 78
    assert op5["coverage"] == pytest.approx(0.78)
    assert op5["selective_risk"] <= 0.05 + 1e-12


def test_risk_coverage_tie_permutation_invariance():
    rng = np.random.default_rng(2026)
    scores = rng.choice([0.0, 0.2, 0.4, 0.8, 1.0], size=120, p=[0.45, 0.2, 0.15, 0.1, 0.1])
    y_err = rng.binomial(1, np.clip(0.08 + 0.75 * scores, 0.05, 0.95))

    s1 = selective_summary(scores, y_err)
    rc1 = risk_coverage_curve(scores, y_err)

    perm = rng.permutation(len(scores))
    s2 = selective_summary(scores[perm], y_err[perm])
    rc2 = risk_coverage_curve(scores[perm], y_err[perm])

    assert np.allclose(rc1["risks"], rc2["risks"], atol=1e-14)
    for k in ("auroc", "auprc", "aurc", "e_aurc", "risk_at_80", "cov_at_5pct_risk"):
        assert s1[k] == pytest.approx(s2[k], abs=1e-14)
