import os
import pytest
import torch

from src.decode import encode_chat_prompt, load_model, trace_question, validate_two_pass
from src.scoring import step_metrics


def test_validate_two_pass_agreement_and_failures():
    logits = torch.tensor([
        [3.0, 1.0, -1.0, -4.0],
        [0.2, 2.5, 2.4, -2.0],
    ])
    ids = torch.tensor([0, 1])
    s1 = step_metrics(logits, ids)
    s2 = step_metrics(logits + 1e-5, ids)
    info = validate_two_pass(s1, s2, ids)
    assert info["max_logprob_diff"] < 1e-4

    # Non-greedy token should fail argmax validation
    bad_step = step_metrics(logits, torch.tensor([1, 1]))
    with pytest.raises(ValueError, match="violates argmax"):
        validate_two_pass(bad_step, bad_step, torch.tensor([1, 1]))

    # Drifted logits (e.g., if repetition_penalty were active in one pass) should fail
    drifted = step_metrics(torch.tensor([[3.0, 1.0, -1.0, -4.0], [0.2, 2.5, 1.0, -2.0]]), ids)
    with pytest.raises(ValueError, match="mismatch"):
        validate_two_pass(s1, drifted, ids, logprob_atol=1e-3)


@pytest.mark.skipif(
    not os.getenv("QWEN_MODEL") and not os.getenv("RUN_MODEL_TESTS"),
    reason="Set QWEN_MODEL or RUN_MODEL_TESTS=1 to run live Qwen integration test",
)
def test_live_two_pass_qwen():
    model, tokenizer = load_model()
    prompt_info = encode_chat_prompt(tokenizer, "What is the capital of France?")
    assert prompt_info["roles"].count("prompt") >= 5

    trace = trace_question(
        model,
        tokenizer,
        dict(
            id="t1",
            category="common_fact",
            question="What is the capital of France? Answer in one word.",
            gold="Paris",
            aliases="",
            entity="France",
        ),
        max_new_tokens=12,
    )
    assert trace["correct"] == 1
    assert trace["agreement"]["max_logprob_diff"] < 2e-3
    assert trace["max_tail_mass"] < 1e-5
    assert trace["summary_answer"]["token_count"] >= 1
