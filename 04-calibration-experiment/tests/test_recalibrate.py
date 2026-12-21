import numpy as np
import pytest

from src.metrics import calibration_summary
from src.recalibrate import (
    TEMP_GRID,
    IsotonicCalibrator,
    PlattCalibrator,
    ScalarTempCalibrator,
    oof_recalibrate,
)


def test_temp_grid_contains_exact_unit_temperature():
    assert 1.0 in TEMP_GRID.tolist()
    assert TEMP_GRID[0] == pytest.approx(0.25)
    assert np.all(np.diff(TEMP_GRID) > 0)


def test_recalibrators_fix_sharpened_overconfidence_and_preserve_ranking():
    rng = np.random.default_rng(2026)
    true_z = rng.normal(-0.2, 1.1, size=300)
    true_p = 1.0 / (1.0 + np.exp(-true_z))
    y = rng.binomial(1, true_p)

    # Simulate instruction-tuned sharpening + positive bias (z_sharp = 3.2 * true_z + 1.8)
    sharp_p = 1.0 / (1.0 + np.exp(-(3.2 * true_z + 1.8)))

    raw_sum = calibration_summary(sharp_p, y)
    assert raw_sum["overconfidence"] > 0.12
    assert raw_sum["ece"] > 0.14

    # Build synthetic lm_head 2-class curves across TEMP_GRID
    logits_2 = np.stack([3.2 * true_z + 1.8, np.zeros_like(true_z)], axis=-1)  # [N, 2]
    curves = []
    for i in range(len(y)):
        z_row = logits_2[i]  # chosen token is index 0
        scaled = z_row[:, None] / TEMP_GRID[None, :]  # [2, G]
        lse = np.log(np.exp(scaled[0]) + np.exp(scaled[1]))
        lp_0 = (scaled[0] - lse)[None, :]  # [1, G]
        curves.append(lp_0)

    oof, diag = oof_recalibrate(sharp_p, y, temp_curves=curves, lm_agg="geom", n_splits=5)
    platt_sum = calibration_summary(oof["platt"], y)
    lm_sum = calibration_summary(oof["lm_head_temp"], y)
    iso_sum = calibration_summary(oof["isotonic"], y)

    assert diag["mean_lm_head_temp"] > 1.5
    assert platt_sum["ece"] < raw_sum["ece"] * 0.5
    assert platt_sum["nll"] < raw_sum["nll"]
    assert lm_sum["nll"] < raw_sum["nll"]
    assert iso_sum["ece"] < raw_sum["ece"]

    # Single-fit Platt and ScalarTemp must be strictly monotonic non-decreasing
    grid = np.linspace(0.01, 0.99, 50)
    pl = PlattCalibrator().fit(sharp_p, y)
    st = ScalarTempCalibrator().fit(sharp_p, y)
    iso = IsotonicCalibrator().fit(sharp_p, y)
    assert np.all(np.diff(pl.predict(grid)) >= -1e-12)
    assert np.all(np.diff(st.predict(grid)) >= -1e-12)
    assert np.all(np.diff(iso.predict(grid)) >= -1e-12)
