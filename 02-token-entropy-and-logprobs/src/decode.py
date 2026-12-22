"""Two-pass greedy decoding and teacher-forced distribution extraction."""
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from .scoring import (
    grade_answer,
    locate_substring_tokens,
    sequence_summary,
    step_metrics,
    tag_continuation_roles,
)

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM_PROMPT = (
    "You are a concise, factual assistant. Follow any format instruction in the "
    "user's question; otherwise answer directly in a short phrase."
)


def validate_two_pass(gen_step, tf_step, gen_ids, logprob_atol=5e-3, logit_tie_tol=1e-4):
    """Verify greedy argmax invariants and agreement between generate() and teacher forcing."""
    gen_ids = torch.as_tensor(gen_ids, dtype=torch.long)
    if gen_step["logprob"].shape != gen_ids.shape or tf_step["logprob"].shape != gen_ids.shape:
        raise ValueError("Mismatched continuation step shapes between passes")

    for label, step in (("generate", gen_step), ("teacher_forced", tf_step)):
        top1_lp = step["top_logprobs"][:, 0]
        chosen_lp = step["logprob"]
        if ((top1_lp - chosen_lp) > logit_tie_tol).any():
            bad = int(((top1_lp - chosen_lp) > logit_tie_tol).nonzero(as_tuple=False)[0].item())
            raise ValueError(
                f"Greedy token violates argmax in {label} pass at step {bad}: "
                f"chosen={chosen_lp[bad].item():.6f}, top1={top1_lp[bad].item():.6f}"
            )

    lp_diff = (gen_step["logprob"] - tf_step["logprob"]).abs().max().item()
    ent_diff = (gen_step["entropy_bits"] - tf_step["entropy_bits"]).abs().max().item()
    if lp_diff > logprob_atol:
        raise ValueError(f"Two-pass logprob mismatch {lp_diff:.6f} exceeds tolerance {logprob_atol}")
    return dict(max_logprob_diff=float(lp_diff), max_entropy_diff=float(ent_diff))


def load_model(model_path=None):
    source = model_path or os.getenv("QWEN_MODEL") or MODEL
    tokenizer = AutoTokenizer.from_pretrained(source)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        # Enforce full IEEE-754 float32 (disable TF32 10-bit mantissa) so KV-cache GEMV and prefill GEMM match
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        source,
        attn_implementation="eager",
        dtype=torch.float32,
    ).to(device).eval()
    return model, tokenizer


def _find_subsequence(haystack, needle):
    n = len(needle)
    if n == 0:
        return -1
    for idx in range(len(haystack) - n + 1):
        if haystack[idx : idx + n] == needle:
            return idx
    return -1


def encode_chat_prompt(tokenizer, question, system_prompt=SYSTEM_PROMPT):
    """Apply chat template and identify exact user-question token boundaries."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    full_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]

    q_ids = tokenizer(question, add_special_tokens=False)["input_ids"]
    start = _find_subsequence(full_ids, q_ids)
    if start >= 0:
        q_span = (start, start + len(q_ids))
    else:
        char_pos = rendered.rfind(question)
        if char_pos < 0:
            raise ValueError("Question text not found in rendered chat prompt")
        char_end = char_pos + len(question)
        idxs = [i for i, (s, e) in enumerate(offsets) if max(s, char_pos) < min(e, char_end)]
        if not idxs:
            raise ValueError("Could not map question character span to tokens")
        q_span = (idxs[0], idxs[-1] + 1)

    roles = ["template"] * len(full_ids)
    for i in range(q_span[0], q_span[1]):
        roles[i] = "prompt"
    return dict(input_ids=full_ids, roles=roles, question_span=q_span, rendered=rendered)


def _eos_id_set(model, tokenizer):
    ids = set()
    raw = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(raw, int):
        ids.add(raw)
    elif isinstance(raw, (list, tuple, set)):
        ids.update(int(x) for x in raw)
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    return ids


def _build_trace_record(
    tokenizer,
    item,
    prompt_info,
    full_ids,
    gen_logits,
    tf_all_logits,
    eos_ids,
    topk,
    tol,
):
    p_len = len(prompt_info["input_ids"])
    gen_ids = full_ids[p_len:]
    g_len = int(gen_ids.numel())
    vocab_size = len(tokenizer)

    tf_scored = step_metrics(tf_all_logits[:-1], full_ids[1:], topk=topk, vocab_size=vocab_size)
    gen_scored = step_metrics(gen_logits, gen_ids, topk=topk, vocab_size=vocab_size)
    tf_cont = {k: v[p_len - 1 :] for k, v in tf_scored.items()}
    agreement = validate_two_pass(gen_scored, tf_cont, gen_ids, logprob_atol=tol)

    question = item["question"]
    gen_list = gen_ids.tolist()
    gen_pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in gen_list]
    is_eos = [tid in eos_ids for tid in gen_list]
    cont_roles = tag_continuation_roles(question, gen_pieces, is_eos)

    scored_ids = full_ids[1:].tolist()
    scored_pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in scored_ids]
    scored_roles = prompt_info["roles"][1:] + cont_roles

    q_start, q_end = prompt_info["question_span"]
    q_pieces = [
        tokenizer.decode([tid], skip_special_tokens=False)
        for tid in prompt_info["input_ids"][q_start:q_end]
    ]
    entity = item.get("entity", "").strip()
    entity_rel_mask = locate_substring_tokens(q_pieces, entity) if entity else [False] * len(q_pieces)

    entity_mask_scored = torch.zeros(len(scored_ids), dtype=torch.bool)
    for offset, flag in enumerate(entity_rel_mask):
        scored_idx = (q_start + offset) - 1
        if flag and 0 <= scored_idx < len(scored_ids):
            entity_mask_scored[scored_idx] = True

    prompt_mask = torch.tensor([r == "prompt" for r in scored_roles], dtype=torch.bool)
    cont_non_eos_mask = torch.tensor(
        [i >= (p_len - 1) and r != "eos" for i, r in enumerate(scored_roles)],
        dtype=torch.bool,
    )
    cont_all_mask = torch.tensor(
        [i >= (p_len - 1) for i in range(len(scored_roles))],
        dtype=torch.bool,
    )
    answer_mask = torch.tensor(
        [r in ("answer_first", "answer") for r in scored_roles],
        dtype=torch.bool,
    )
    boiler_mask = torch.tensor([r == "boilerplate" for r in scored_roles], dtype=torch.bool)

    response_text = "".join(p for p, e in zip(gen_pieces, is_eos) if not e).strip()
    aliases = [a.strip() for a in item.get("aliases", "").split("|") if a.strip()]
    correct = grade_answer(
        response_text,
        item.get("gold", ""),
        aliases=aliases,
        category=item.get("category", ""),
    )

    top_decoded = [
        [tokenizer.decode([int(tid)], skip_special_tokens=False) for tid in row.tolist()]
        for row in tf_scored["top_ids"]
    ]

    return dict(
        id=item["id"],
        category=item["category"],
        pair_id=item.get("pair_id", ""),
        entity=entity,
        question=question,
        gold=item.get("gold", ""),
        aliases=item.get("aliases", ""),
        response=response_text,
        correct=int(bool(correct)),
        hit_eos=int(any(is_eos)),
        prompt_len=p_len,
        gen_len=g_len,
        vocab_size=vocab_size,
        logit_width=int(tf_all_logits.size(-1)),
        max_tail_mass=float(tf_scored["tail_mass"].max().item()),
        agreement=agreement,
        scored_ids=scored_ids,
        scored_pieces=scored_pieces,
        scored_roles=scored_roles,
        entity_mask=entity_mask_scored,
        top_decoded=top_decoded,
        metrics=tf_scored,
        summary_full=sequence_summary(tf_scored, cont_non_eos_mask),
        summary_with_eos=sequence_summary(tf_scored, cont_all_mask),
        summary_answer=sequence_summary(tf_scored, answer_mask),
        summary_boilerplate=sequence_summary(tf_scored, boiler_mask),
        summary_prompt=sequence_summary(tf_scored, prompt_mask),
        summary_entity=sequence_summary(tf_scored, entity_mask_scored),
    )


@torch.inference_mode()
def trace_question(
    model,
    tokenizer,
    item,
    max_new_tokens=32,
    topk=5,
    system_prompt=SYSTEM_PROMPT,
):
    """Run greedy generation + teacher-forced rescoring on one question dict."""
    prompt_info = encode_chat_prompt(tokenizer, item["question"], system_prompt=system_prompt)
    prompt_ids = prompt_info["input_ids"]
    p_len = len(prompt_ids)
    if p_len < 2:
        raise ValueError("Chat prompt must contain at least 2 tokens")

    device = next(model.parameters()).device
    eos_ids = _eos_id_set(model, tokenizer)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    gen_cfg = GenerationConfig(
        do_sample=False,
        num_beams=1,
        temperature=None,
        top_p=None,
        top_k=None,
        repetition_penalty=1.0,
        max_new_tokens=int(max_new_tokens),
        eos_token_id=sorted(eos_ids) if eos_ids else None,
        pad_token_id=pad_id,
    )

    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    gen_out = model.generate(
        input_ids=inp,
        attention_mask=torch.ones_like(inp),
        generation_config=gen_cfg,
        output_logits=True,
        return_dict_in_generate=True,
        use_cache=True,
    )

    full_ids = gen_out.sequences[0].cpu()
    g_len = int(full_ids.numel() - p_len)
    if g_len < 1 or len(gen_out.logits) != g_len:
        raise ValueError("Unexpected generated token or logit count")
    gen_logits = torch.stack([step_l[0] for step_l in gen_out.logits], dim=0)

    full_inp = full_ids.unsqueeze(0).to(device)
    tf_all_logits = model(
        input_ids=full_inp,
        attention_mask=torch.ones_like(full_inp),
        use_cache=False,
    ).logits[0]

    tol = 1.5e-2 if device.type == "cuda" else 2e-3
    return _build_trace_record(
        tokenizer, item, prompt_info, full_ids, gen_logits, tf_all_logits, eos_ids, topk, tol
    )


@torch.inference_mode()
def trace_batch(
    model,
    tokenizer,
    batch_items,
    max_new_tokens=32,
    topk=5,
    system_prompt=SYSTEM_PROMPT,
):
    """Left-padded batched greedy generation verified per item by unpadded teacher forcing."""
    if len(batch_items) == 1:
        return [trace_question(model, tokenizer, batch_items[0], max_new_tokens, topk, system_prompt)]

    prompts = [encode_chat_prompt(tokenizer, it["question"], system_prompt=system_prompt) for it in batch_items]
    device = next(model.parameters()).device
    eos_ids = _eos_id_set(model, tokenizer)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    max_p = max(len(p["input_ids"]) for p in prompts)

    batch_ids = []
    batch_mask = []
    for p in prompts:
        pad_n = max_p - len(p["input_ids"])
        batch_ids.append([pad_id] * pad_n + p["input_ids"])
        batch_mask.append([0] * pad_n + [1] * len(p["input_ids"]))

    inp = torch.tensor(batch_ids, dtype=torch.long, device=device)
    mask = torch.tensor(batch_mask, dtype=torch.long, device=device)
    gen_cfg = GenerationConfig(
        do_sample=False,
        num_beams=1,
        temperature=None,
        top_p=None,
        top_k=None,
        repetition_penalty=1.0,
        max_new_tokens=int(max_new_tokens),
        eos_token_id=sorted(eos_ids) if eos_ids else None,
        pad_token_id=pad_id,
    )

    gen_out = model.generate(
        input_ids=inp,
        attention_mask=mask,
        generation_config=gen_cfg,
        output_logits=True,
        return_dict_in_generate=True,
        use_cache=True,
    )

    tol = 1.5e-2 if device.type == "cuda" else 2e-3
    results = []
    for row_idx, (item, p_info) in enumerate(zip(batch_items, prompts)):
        raw_gen = gen_out.sequences[row_idx, max_p:].cpu().tolist()
        stop = next((i + 1 for i, tid in enumerate(raw_gen) if tid in eos_ids), len(raw_gen))
        stop = max(stop, 1)
        gen_slice = torch.tensor(raw_gen[:stop], dtype=torch.long)
        full_ids = torch.cat([torch.tensor(p_info["input_ids"], dtype=torch.long), gen_slice])
        gen_logits = torch.stack([gen_out.logits[s][row_idx] for s in range(stop)], dim=0)

        full_inp = full_ids.unsqueeze(0).to(device)
        tf_all_logits = model(
            input_ids=full_inp,
            attention_mask=torch.ones_like(full_inp),
            use_cache=False,
        ).logits[0]

        try:
            rec = _build_trace_record(
                tokenizer, item, p_info, full_ids, gen_logits, tf_all_logits, eos_ids, topk, tol
            )
        except ValueError:
            rec = trace_question(model, tokenizer, item, max_new_tokens, topk, system_prompt)
        results.append(rec)
    return results
