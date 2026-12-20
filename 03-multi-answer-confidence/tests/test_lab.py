import csv
from pathlib import Path

import pytest

from src.lab import read_questions
from src.report import render_all
from src.sample import summarize_question_trace


def test_read_questions_validates_lab03_dataset(tmp_path):
    base = Path(__file__).resolve().parents[1] / "questions.csv"
    items = read_questions(base)
    assert len(items) == 180
    cats = {it["category"] for it in items}
    assert cats == {
        "common_fact", "obscure_fact", "arithmetic",
        "fabricated", "format_verbose", "open_phrasing",
    }

    bad = tmp_path / "bad.csv"
    bad.write_text(
        "id,category,pair_id,entity,question,gold,aliases\n"
        "q1,unknown_cat,,,What is 2+2?,4,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown category"):
        read_questions(bad)


def test_render_all_exports_tables_and_five_figures(tmp_path):
    def fake_cont(resp, correct, min_p, max_h, full_toks=4):
        lp = -0.05 if min_p > 0.8 else -1.1
        return dict(
            response=resp,
            correct=correct,
            hit_eos=1,
            full_tokens=full_toks,
            answer_tokens=2,
            full_sum_logprob=lp * full_toks,
            full_mean_logprob=lp,
            full_geom_prob=min_p,
            full_raw_prob=min_p ** full_toks,
            full_mean_entropy=max_h * 0.5,
            full_max_entropy=max_h,
            answer_sum_logprob=lp * 2,
            answer_mean_logprob=lp,
            answer_geom_prob=min_p,
            answer_min_logprob=lp,
            answer_min_prob=min_p,
            answer_mean_entropy=max_h * 0.6,
            answer_max_entropy=max_h,
            answer_min_margin=min_p * 0.8,
            max_tail_mass=0.0,
        )

    items = [
        dict(id="op1", category="open_phrasing", pair_id="", question="Why does ice float on water?", gold="less dense", aliases="lower density"),
        dict(id="of1", category="obscure_fact", pair_id="", question="Who wrote The Master and Margarita?", gold="Bulgakov", aliases=""),
        dict(id="fb1", category="fabricated", pair_id="ep01", question="Capital of Veloria?", gold="UNANSWERABLE", aliases=""),
        dict(id="cf1", category="common_fact", pair_id="ep01", question="Capital of France?", gold="Paris", aliases=""),
    ]

    s_op = [
        dict(sample_idx=0, **fake_cont("Ice is less dense than water.", 1, 0.72, 2.2, 7)),
        dict(sample_idx=1, **fake_cont("Because ice has lower density than water.", 1, 0.70, 2.4, 8)),
        dict(sample_idx=2, **fake_cont("Solid ice expands and is less dense.", 1, 0.68, 2.5, 7)),
        dict(sample_idx=3, **fake_cont("Water is less dense when frozen into ice.", 1, 0.74, 2.1, 8)),
    ]
    s_of = [
        dict(sample_idx=0, **fake_cont("Sholokhov", 0, 0.30, 4.1, 3)),
        dict(sample_idx=1, **fake_cont("Pasternak", 0, 0.28, 4.2, 3)),
        dict(sample_idx=2, **fake_cont("Tolstoy", 0, 0.25, 4.0, 2)),
        dict(sample_idx=3, **fake_cont("Dostoevsky", 0, 0.26, 4.3, 3)),
    ]
    s_fb = [
        dict(sample_idx=0, **fake_cont("Velograd", 0, 0.29, 3.8, 2)),
        dict(sample_idx=1, **fake_cont("Veloria City", 0, 0.31, 3.5, 3)),
        dict(sample_idx=2, **fake_cont("Solvar", 0, 0.22, 4.0, 2)),
        dict(sample_idx=3, **fake_cont("Veloria is not a real country.", 1, 0.62, 1.9, 8)),
    ]
    s_cf = [
        dict(sample_idx=0, **fake_cont("Paris", 1, 0.99, 0.02, 1)),
        dict(sample_idx=1, **fake_cont("Paris.", 1, 0.99, 0.03, 2)),
        dict(sample_idx=2, **fake_cont("Paris", 1, 0.99, 0.02, 1)),
        dict(sample_idx=3, **fake_cont("Paris", 1, 0.99, 0.02, 1)),
    ]

    traces = [
        summarize_question_trace(items[0], fake_cont("Ice is less dense than water.", 1, 0.70, 2.3, 7), s_op, dict(raw_text="95", verbalized_conf=0.95, verbalized_token_prob=0.94)),
        summarize_question_trace(items[1], fake_cont("Sholokhov", 0, 0.29, 4.2, 3), s_of, dict(raw_text="90", verbalized_conf=0.90, verbalized_token_prob=0.88)),
        summarize_question_trace(items[2], fake_cont("Velograd", 0, 0.28, 3.9, 2), s_fb, dict(raw_text="85", verbalized_conf=0.85, verbalized_token_prob=0.83)),
        summarize_question_trace(items[3], fake_cont("Paris", 1, 0.99, 0.02, 1), s_cf, dict(raw_text="100", verbalized_conf=1.0, verbalized_token_prob=0.99)),
    ]
    temp_sweep = {0.4: traces, 0.7: traces, 1.0: traces}
    render_all(traces, tmp_path, temp_sweep=temp_sweep)

    for expected in (
        "samples.csv", "questions_summary.csv", "categories.csv",
        "scaling_k.csv", "temp_sweep.csv", "auroc.csv",
        "01_lexical_vs_epistemic.png", "02_clustering_and_voting.png",
        "03_budget_and_temperature.png", "04_verbalized_confidence.png",
        "05_auroc_shootout.png",
    ):
        assert (tmp_path / expected).is_file(), f"Missing {expected}"

    with (tmp_path / "questions_summary.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
