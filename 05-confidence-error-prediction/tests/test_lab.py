import importlib.util
import os
from pathlib import Path

import pytest

from src.extract import (
    MODEL,
    compute_semantic_entropy,
    extract_whitebox_batch,
    grade_answer,
    load_model,
)
from src.lab import read_questions
from src.report import TIER_ORDER, render_all


def _load_synthetic_builder():
    spec = importlib.util.spec_from_file_location(
        "_lab05_test_models", Path(__file__).with_name("test_models.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._make_synthetic_dataset


def test_questions_csv_schema_and_tier_balance():
    q_path = Path(__file__).resolve().parents[1] / "questions.csv"
    items = read_questions(q_path)
    assert len(items) == 240
    for tier in TIER_ORDER:
        sub = [it for it in items if it["tier"] == tier]
        assert len(sub) == 48
    unans = [it for it in items if it["gold"] == "UNANSWERABLE"]
    assert len(unans) == 24


def test_semantic_entropy_and_grading():
    assert compute_semantic_entropy("What is the capital of France?", ["Paris", "Paris.", "The capital is Paris"]) == pytest.approx(0.0)
    ent_split = compute_semantic_entropy("Who wrote Ravenshollow?", ["Marlowe", "Kyd", "Jonson", "Greene"])
    assert ent_split == pytest.approx(2.0)
    assert grade_answer("Korvathium does not exist on the periodic table.", "UNANSWERABLE")
    assert not grade_answer("Fe", "UNANSWERABLE")


def test_end_to_end_report_and_figures(tmp_path):
    make_synthetic_dataset = _load_synthetic_builder()
    records, prompt_cube, answer_cube, _ = make_synthetic_dataset(n=60, d_depths=6, h_dim=32, seed=9)
    out_dir = tmp_path / "run_test"
    render_all(records, prompt_cube, answer_cube, out_dir)

    for csv_name in (
        "layer_probes.csv",
        "indicators.csv",
        "risk_coverage.csv",
        "budgets.csv",
        "predictions_audit.csv",
    ):
        assert (out_dir / csv_name).is_file()
        assert (out_dir / csv_name).stat().st_size > 100

    for png_name in (
        "01_layerwise_error_probes.png",
        "02_single_signal_discrimination.png",
        "03_risk_coverage_abstention.png",
        "04_combiners_and_domain_shift.png",
        "05_hard_failure_autopsy.png",
    ):
        assert (out_dir / png_name).is_file()
        assert (out_dir / png_name).stat().st_size > 15_000


@pytest.mark.skipif(os.getenv("RUN_MODEL_TESTS") != "1", reason="Set RUN_MODEL_TESTS=1 for live Qwen test")
def test_live_qwen_29layer_whitebox_extractor():
    model, tokenizer = load_model(MODEL)
    sample_items = [
        dict(id="t1_01", tier="tier1_easy", question="What is the capital city of France?", gold="Paris", aliases=""),
        dict(id="t4_08", tier="tier4_hard_math", question="What is 69 multiplied by 77?", gold="5313", aliases=""),
    ]
    recs, hp, ha = extract_whitebox_batch(model, tokenizer, sample_items, max_new_tokens=10)
    assert len(recs) == 2
    assert hp.shape == (2, 29, 1536)
    assert ha.shape == (2, 29, 1536)
    # Depth-0 prompt embedding at `<|im_start|>assistant\n` is identical across questions
    assert abs(float((hp[0, 0] - hp[1, 0]).max())) < 1e-6
    # Depth-28 prompt hidden state diverges strongly after attending to different questions
    assert float(abs(hp[0, 28] - hp[1, 28]).max()) > 0.1
    assert recs[0]["correct"] == 1
    assert 0.0 <= recs[0]["answer_min_margin"] <= 1.0
    assert recs[0]["prompt_mean_surprisal"] > 0.0
