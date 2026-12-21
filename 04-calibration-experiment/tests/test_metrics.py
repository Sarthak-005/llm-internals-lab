import numpy as np
import pytest

from src.metrics import (
    adaptive_bins,
    brier_decomposition,
    calibration_summary,
    equal_width_bins,
)


def test_perfect_calibration_and_base_rate_control():
    # Perfectly calibrated discrete forecast: 50 items at p=0.2 (10 right), 50 items at p=0.8 (40 right)
    probs = np.array([0.2] * 50 + [0.8] * 50)
    labels = np.array([1] * 10 + [0] * 40 + [1] * 40 + [0] * 10)
    s = calibration_summary(probs, labels, n_bins=10)
    assert s["ece"] == pytest.approx(0.0, abs=1e-12)
    assert s["adaptive_ece"] == pytest.approx(0.0, abs=1e-12)
    assert s["overconfidence"] == pytest.approx(0.0, abs=1e-12)
    assert s["reliability"] == pytest.approx(0.0, abs=1e-12)
    assert s["resolution"] > 0.08
    assert s["auroc"] > 0.75

    # Constant base-rate control: zero ECE and zero reliability error, yet zero resolution and 0.50 AUROC
    base = np.full(100, 0.50)
    sb = calibration_summary(base, labels, n_bins=10)
    assert sb["ece"] == pytest.approx(0.0, abs=1e-12)
    assert sb["reliability"] == pytest.approx(0.0, abs=1e-12)
    assert sb["resolution"] == pytest.approx(0.0, abs=1e-12)
    assert sb["auroc"] == pytest.approx(0.5)


def test_brier_decomposition_exact_identity_on_continuous_scores():
    rng = np.random.default_rng(123)
    probs = rng.uniform(0.0, 1.0, size=250)
    labels = rng.binomial(1, 0.6 * probs + 0.1)
    d = brier_decomposition(probs, labels, n_bins=10)
    reconstructed = d["reliability"] - d["resolution"] + d["uncertainty"] + d["within_bin"]
    assert reconstructed == pytest.approx(d["brier"], abs=1e-12)


def test_overconfidence_vs_underconfidence_sign():
    labels = np.array([1, 1, 0, 0] * 10)  # 50% accuracy
    over = calibration_summary(np.full(40, 0.90), labels)
    under = calibration_summary(np.full(40, 0.20), labels)
    assert over["overconfidence"] == pytest.approx(0.40)
    assert under["overconfidence"] == pytest.approx(-0.30)
    assert over["ece"] == pytest.approx(0.40)
    assert under["ece"] == pytest.approx(0.30)


def test_bin_counts_sum_to_n():
    rng = np.random.default_rng(7)
    p = np.concatenate([[0.0, 1.0], rng.uniform(0, 1, 73)])
    y = rng.integers(0, 2, size=len(p))
    assert sum(b["count"] for b in equal_width_bins(p, y, 10)) == len(p)
    assert sum(b["count"] for b in adaptive_bins(p, y, 10)) == len(p)


def test_adaptive_ece_permutation_invariant_with_ties():
    rng = np.random.default_rng(99)
    p = rng.choice([0.2, 0.4, 0.6, 0.8, 1.0], size=120, p=[0.1, 0.1, 0.15, 0.25, 0.4])
    y = rng.binomial(1, np.clip(p - 0.15, 0.05, 0.95))
    s1 = calibration_summary(p, y, n_bins=10)
    perm = rng.permutation(len(p))
    s2 = calibration_summary(p[perm], y[perm], n_bins=10)
    for key in ("ece", "adaptive_ece", "mce", "brier", "nll", "auroc"):
        assert s1[key] == pytest.approx(s2[key], abs=1e-14)
