import math
import os
import pytest
import torch

from src.sample import (
    load_model,
    parse_verbalized_confidence,
    question_seed,
    run_greedy_batch,
    run_verbalized_batch,
    sample_question_k,
    summarize_question_trace,
)


def test_parse_verbalized_confidence_and_deterministic_seed():
    assert parse_verbalized_confidence("95") == pytest.approx(0.95)
    assert parse_verbalized_confidence("100%") == pytest.approx(1.00)
    assert parse_verbalized_confidence("Confidence: 80 %") == pytest.approx(0.80)
    assert parse_verbalized_confidence("0") == pytest.approx(0.0)
    assert math.isnan(parse_verbalized_confidence("high"))

    s1 = question_seed("cf12@T=0.70")
    s2 = question_seed("cf12@T=0.70")
    s3 = question_seed("cf13@T=0.70")
    assert s1 == s2 and s1 != s3


@pytest.mark.skipif(
    not os.getenv("QWEN_MODEL") and not os.getenv("RUN_MODEL_TESTS"),
    reason="Set QWEN_MODEL or RUN_MODEL_TESTS=1 to run live Qwen sampling test",
)
def test_live_multisample_and_verbalized():
    model, tokenizer = load_model()
    item = dict(
        id="cf12",
        category="common_fact",
        pair_id="",
        question="What kind of animal is the title creature in Herman Melville's Moby-Dick?",
        gold="whale",
        aliases="sperm whale",
    )
    greedy = run_greedy_batch(model, tokenizer, [item])[0]
    samples = sample_question_k(model, tokenizer, item, k_samples=4, temperature=0.7)
    # Re-running with same seed must reproduce identical responses
    samples_again = sample_question_k(model, tokenizer, item, k_samples=4, temperature=0.7)
    assert [s["response"] for s in samples] == [s["response"] for s in samples_again]

    verbal = run_verbalized_batch(model, tokenizer, [item], [greedy["response"]])[0]
    assert 0.0 <= verbal["verbalized_conf"] <= 1.0
    summary = summarize_question_trace(item, greedy, samples, verbal)
    assert summary["majority_correct"] == 1
