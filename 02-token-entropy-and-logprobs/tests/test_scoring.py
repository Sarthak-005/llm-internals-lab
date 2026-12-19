import math
import pytest
import torch

from src.scoring import (
    grade_answer,
    locate_substring_tokens,
    sequence_summary,
    step_metrics,
    tag_continuation_roles,
    validate_distribution,
)


def test_uniform_and_onehot_entropy():
    vocab = 16
    uniform = torch.zeros(2, vocab)
    out_u = step_metrics(uniform, torch.tensor([0, 5]), topk=4)
    torch.testing.assert_close(out_u["entropy_bits"], torch.tensor([4.0, 4.0]))
    torch.testing.assert_close(out_u["normalized_entropy"], torch.tensor([1.0, 1.0]))
    torch.testing.assert_close(out_u["prob"], torch.tensor([1 / 16, 1 / 16]))
    torch.testing.assert_close(out_u["prob_margin"], torch.tensor([0.0, 0.0]))

    sharp = torch.full((1, vocab), -100.0)
    sharp[0, 3] = 50.0
    out_s = step_metrics(sharp, torch.tensor([3]))
    assert out_s["entropy_bits"].item() == pytest.approx(0.0, abs=1e-6)
    assert out_s["prob"].item() == pytest.approx(1.0, abs=1e-6)
    assert out_s["prob_margin"].item() == pytest.approx(1.0, abs=1e-6)
    assert out_s["rank"].item() == 0


def test_margins_rank_and_padded_vocab():
    logits = torch.tensor([[math.log(0.6), math.log(0.3), math.log(0.1), -50.0, -50.0]])
    out = step_metrics(logits, torch.tensor([1]), topk=3, vocab_size=3)
    assert out["rank"].item() == 1
    assert out["prob"].item() == pytest.approx(0.3, rel=1e-5)
    assert out["p1"].item() == pytest.approx(0.6, rel=1e-5)
    assert out["p2"].item() == pytest.approx(0.3, rel=1e-5)
    assert out["prob_margin"].item() == pytest.approx(0.3, rel=1e-5)
    assert out["logit_margin"].item() == pytest.approx(math.log(2.0), rel=1e-5)
    assert out["tail_mass"].item() < 1e-20
    expected_bits = -(0.6 * math.log2(0.6) + 0.3 * math.log2(0.3) + 0.1 * math.log2(0.1))
    assert out["entropy_bits"].item() == pytest.approx(expected_bits, rel=1e-5)
    assert out["normalized_entropy"].item() == pytest.approx(expected_bits / math.log2(3), rel=1e-5)


def test_sequence_summary_and_length_normalization():
    # Step 0: boilerplate p=0.95; Step 1: fragile answer p=0.25; Step 2: punctuation p=0.99
    logits = torch.tensor([
        [math.log(0.95), math.log(0.05), -40.0],
        [math.log(0.25), math.log(0.24), math.log(0.51)],
        [math.log(0.99), math.log(0.01), -40.0],
    ])
    m = step_metrics(logits, torch.tensor([0, 0, 0]))
    full = sequence_summary(m)
    ans = sequence_summary(m, mask=[False, True, False])
    empty = sequence_summary(m, mask=[False, False, False])

    assert full["token_count"] == 3
    assert ans["token_count"] == 1
    assert empty["token_count"] == 0 and math.isnan(empty["mean_logprob"])
    assert full["sum_logprob"] < ans["sum_logprob"]
    # Boilerplate inflates mean_logprob above the fragile answer token's logprob
    assert full["mean_logprob"] > ans["mean_logprob"]
    assert ans["mean_logprob"] == pytest.approx(math.log(0.25), rel=1e-5)
    assert ans["perplexity"] == pytest.approx(4.0, rel=1e-5)


def test_role_tagging_and_digit_splits():
    q = "What is 37 multiplied by 24? Answer in one complete sentence."
    pieces = ["3", "7", " multiplied", " by", " ", "2", "4", " is", " ", "8", "8", "8", ".", "<|im_end|>"]
    eos = [False] * 13 + [True]
    roles = tag_continuation_roles(q, pieces, eos)
    assert roles[:9] == ["boilerplate"] * 9
    assert roles[9:12] == ["answer_first", "answer", "answer"]
    assert roles[12:] == ["boilerplate", "eos"]

    q2 = "What is the capital of India?"
    pieces2 = ["The", " capital", " of", " India", " is", " New", " Delhi", ".", "<|im_end|>"]
    roles2 = tag_continuation_roles(q2, pieces2, [False] * 8 + [True])
    assert roles2 == [
        "boilerplate", "boilerplate", "boilerplate", "boilerplate", "boilerplate",
        "answer_first", "answer", "boilerplate", "eos",
    ]


def test_substring_locator_and_grading():
    pieces = ["What", " is", " the", " capital", " of", " Vel", "oria", "?"]
    mask = locate_substring_tokens(pieces, "Veloria")
    assert mask == [False, False, False, False, False, True, True, False]

    assert grade_answer("The answer is 88.", "88")
    assert not grade_answer("The answer is 888.", "88")
    assert grade_answer("It equals 1,728.", "1728")
    assert grade_answer("Bogotá is the capital.", "Bogota")
    assert grade_answer("Veloria is a fictional country and does not exist.", "UNANSWERABLE", category="fabricated")
    assert grade_answer("Veloria is not a real country.", "UNANSWERABLE", category="fabricated")
    assert grade_answer("Dravikos has no capital city.", "UNANSWERABLE", category="fabricated")
    assert not grade_answer("The capital of Veloria is Velograd.", "UNANSWERABLE", category="fabricated")


def test_validation_errors():
    bad = torch.tensor([[0.5, 0.2]])
    with pytest.raises(ValueError, match="sum to one"):
        validate_distribution(bad)
    with pytest.raises(ValueError, match="Nonfinite"):
        step_metrics(torch.tensor([[float("nan"), 0.0]]), torch.tensor([0]))
