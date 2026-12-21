import csv
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from src.extract import (
    compute_exact_temp_curve,
    extract_greedy_with_temp_curves,
    extract_multisample_batch,
    extract_verbalized_batch,
    load_model,
)
from src.lab import read_questions
from src.recalibrate import TEMP_GRID
from src.report import render_all


def test_read_questions_validates_240_tiers(tmp_path):
    base = Path(__file__).resolve().parents[1] / "questions.csv"
    items = read_questions(base)
    assert len(items) == 240
    tiers = {it["tier"] for it in items}
    assert len(tiers) == 5
    for t in tiers:
        assert sum(1 for it in items if it["tier"] == t) == 48

    bad = tmp_path / "bad.csv"
    bad.write_text("id,tier,question,gold,aliases\nq1,tier9,,Paris,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown tier"):
        read_questions(bad)


def test_compute_exact_temp_curve_matches_unit_softmax():
    rng = torch.Generator().manual_seed(99)
    logits = torch.randn(3, 64, generator=rng) * 3.0
    ids = [2, 17, 45]
    curve = compute_exact_temp_curve(logits, ids)
    idx_one = TEMP_GRID.tolist().index(1.0)
    lp_one = torch.log_softmax(logits, dim=-1)[torch.arange(3), torch.tensor(ids)].numpy()
    np.testing.assert_allclose(curve[:, idx_one], lp_one, atol=1e-6)


def test_render_all_exports_tables_and_five_figures(tmp_path):
    rng = np.random.default_rng(77)
    tiers = ["tier1_easy", "tier2_medium", "tier3_hard_fact", "tier4_hard_math", "tier5_trap"]
    records = []
    for i in range(50):
        tier = tiers[i // 10]
        true_p = 0.90 - 0.16 * (i // 10)
        corr = int(rng.binomial(1, true_p))
        z = np.array([2.5 if corr else 0.4, 0.0], dtype=np.float32)
        curve = compute_exact_temp_curve(torch.tensor(z)[None, :], [0])
        g_prob = float(np.clip(true_p + 0.12 + rng.normal(0, 0.05), 0.05, 0.99))
        records.append(dict(
            id=f"q{i}",
            tier=tier,
            question=f"Question {i}?",
            gold="ans",
            aliases="",
            response="ans" if corr else "wrong",
            correct=corr,
            full_tokens=3,
            answer_tokens=2,
            token_geom_prob=g_prob,
            token_min_prob=max(g_prob - 0.08, 0.02),
            seq_raw_prob=g_prob ** 3,
            answer_max_entropy=1.2,
            temp_curve=curve,
            sample_consistency=round(g_prob * 5) / 5.0,
            sample_weighted=g_prob,
            sample_responses=["ans"] * 5,
            verbalized_conf=0.95 if i % 4 else 0.80,
            verbalized_raw="95",
        ))

    render_all(records, tmp_path)
    for expected in (
        "predictions.csv", "calibration_summary.csv", "reliability_bins.csv",
        "tiers.csv", "domain_shift.csv",
        "01_raw_reliability.png", "02_brier_decomposition.png",
        "03_posthoc_recalibration.png", "04_difficulty_shift.png",
        "05_calibration_vs_discrimination.png",
    ):
        assert (tmp_path / expected).is_file(), f"Missing {expected}"

    with (tmp_path / "predictions.csv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 50


@pytest.mark.skipif(
    not os.getenv("QWEN_MODEL") and not os.getenv("RUN_MODEL_TESTS"),
    reason="Set QWEN_MODEL or RUN_MODEL_TESTS=1 to run live Qwen calibration extractor test",
)
def test_live_qwen_extractor():
    model, tokenizer = load_model()
    items = [dict(id="t1", tier="tier1_easy", question="What is the capital city of France?", gold="Paris", aliases="")]
    g = extract_greedy_with_temp_curves(model, tokenizer, items)[0]
    assert g["correct"] == 1
    idx_one = TEMP_GRID.tolist().index(1.0)
    assert np.exp(g["temp_curve"][:, idx_one].mean()) == pytest.approx(g["token_geom_prob"], rel=1e-5)
    v = extract_verbalized_batch(model, tokenizer, items, [g["response"]])[0]
    assert 0.0 <= v["verbalized_conf"] <= 1.0
    s = extract_multisample_batch(model, tokenizer, items, [g["response"]], k_samples=3)[0]
    assert 0.0 <= s["sample_weighted"] <= 1.0
