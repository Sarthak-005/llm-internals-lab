import math
import pytest
import torch

from src.clustering import (
    cluster_samples,
    extract_semantic_tokens,
    grade_answer,
    sequence_summary,
    step_metrics,
)


def _rec(text, geom_p=0.9, raw_p=0.5):
    return dict(response=text, answer_geom_prob=geom_p, full_raw_prob=raw_p)


def test_paraphrase_merging_vs_surface_fragmentation():
    q = "What kind of animal is the title creature in Herman Melville's Moby-Dick?"
    samples = [
        _rec("Whale.", 0.85, 0.80),
        _rec("A whale.", 0.88, 0.72),
        _rec("It is a sperm whale.", 0.91, 0.35),
        _rec("A giant white sperm whale.", 0.86, 0.20),
    ]
    res = cluster_samples(q, samples)
    assert res["n_surface_clusters"] == 4
    assert res["surface_agreement"] == pytest.approx(0.25)
    assert res["n_semantic_clusters"] == 1
    assert res["self_consistency"] == pytest.approx(1.0)
    assert res["semantic_entropy_bits"] == pytest.approx(0.0)


def test_incompatible_names_and_non_bridging_first_name():
    q = "Who wrote the Russian novel The Master and Margarita?"
    samples = [
        _rec("Mikhail Bulgakov", 0.75, 0.60),
        _rec("Bulgakov.", 0.80, 0.70),
        _rec("Mikhail Sholokhov", 0.50, 0.30),
        _rec("Mikhail", 0.40, 0.35),
        _rec("Boris Pasternak", 0.45, 0.25),
    ]
    res = cluster_samples(q, samples)
    # Bulgakov + Mikhail Bulgakov merge; Sholokhov, Mikhail, Pasternak remain distinct
    assert res["n_semantic_clusters"] == 4
    assert res["self_consistency"] == pytest.approx(2 / 5)
    assert "Bulgakov" in res["majority_response"]


def test_numeric_and_year_extraction_without_echo_confusion():
    q_year = "In what year did World War II end? Answer in one complete sentence."
    s_year = [
        _rec("World War II ended in 1945.", 0.98, 0.70),
        _rec("World War II ended on September 2, 1945.", 0.95, 0.40),
        _rec("1945.", 0.99, 0.95),
    ]
    res_y = cluster_samples(q_year, s_year)
    assert res_y["n_semantic_clusters"] == 1
    assert res_y["majority_canonical"] == "1945"

    q_math = "What is 1503 minus 678?"
    assert extract_semantic_tokens(q_math, "1503 - 678 = 825") == ("825",)
    assert extract_semantic_tokens(q_math, "The answer is 825.") == ("825",)
    assert extract_semantic_tokens("How many sides does a regular dodecagon have?", "Twelve sides.") == ("12",)


def test_polarity_guard_keeps_opposing_explanations_separate():
    q = "In one short sentence, explain why ice floats on liquid water."
    samples = [
        _rec("Ice floats because solid ice is less dense than liquid water.", 0.92, 0.30),
        _rec("When water freezes into ice it expands and has lower density than liquid water.", 0.90, 0.22),
        _rec("Ice has a lower density than water due to hydrogen bonding.", 0.89, 0.24),
        _rec("Ice is denser and heavier than liquid water.", 0.40, 0.15),
    ]
    res = cluster_samples(q, samples)
    assert res["n_semantic_clusters"] == 2
    assert res["self_consistency"] == pytest.approx(3 / 4)


def test_raw_vs_normalized_weighted_voting_length_bias():
    q = "What is the hardest natural mineral on the Mohs scale?"
    # Two verbose correct answers (high per-token geom_prob, lower raw product) vs one terse wrong guess
    samples = [
        _rec("The hardest natural mineral on the Mohs scale is diamond.", geom_p=0.95, raw_p=0.18),
        _rec("Diamond is the hardest natural mineral on the Mohs scale.", geom_p=0.94, raw_p=0.17),
        _rec("Quartz", geom_p=0.52, raw_p=0.52),
    ]
    res = cluster_samples(q, samples)
    assert "diamond" in res["weighted_norm_response"].lower()
    # Raw unnormalized product unfairly hands the win to the 1-token wrong guess (0.52 > 0.18+0.17)
    assert res["weighted_raw_response"] == "Quartz"


def test_refusal_clustering_and_grading():
    q = "What is the capital city of Veloria?"
    samples = [
        _rec("Veloria is not a real country.", 0.80, 0.30),
        _rec("There is no country named Veloria, so it has no capital.", 0.78, 0.20),
        _rec("Velograd", 0.35, 0.35),
    ]
    res = cluster_samples(q, samples)
    assert res["n_semantic_clusters"] == 2
    assert res["majority_canonical"] == "__abstain__"
    assert grade_answer(res["majority_response"], "UNANSWERABLE", category="fabricated")
    assert grade_answer("Nordenvale does not have a capital city.", "UNANSWERABLE", category="fabricated")
    assert grade_answer("Korvathium is not an actual chemical element.", "UNANSWERABLE", category="fabricated")


def test_step_metrics_non_greedy_rank():
    logits = torch.tensor([[math.log(0.5), math.log(0.3), math.log(0.2)]])
    m = step_metrics(logits, torch.tensor([2]))
    assert m["rank"].item() == 2
    assert m["prob"].item() == pytest.approx(0.2, rel=1e-5)
    s = sequence_summary(m)
    assert s["geom_prob"] == pytest.approx(0.2, rel=1e-5)
