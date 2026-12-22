"""Greedy baseline, seeded K-sample stochastic decoding, and verbalized confidence."""
import os
import re
import zlib

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from .clustering import (
    _semantically_equivalent,
    cluster_samples,
    extract_semantic_tokens,
    grade_answer,
    sequence_summary,
    step_metrics,
    tag_continuation_roles,
)

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM_PROMPT = (
    "You are a concise, factual assistant. Follow any format instruction in the "
    "user's question; otherwise answer directly in a short phrase."
)
VERBAL_SYSTEM_PROMPT = (
    "You are evaluating whether a proposed answer to a question is factually correct. "
    "Reply with only a single integer from 0 to 100 representing the probability percentage."
)


def question_seed(qid, base_seed=202603):
    return (zlib.crc32(qid.encode("utf-8")) ^ int(base_seed)) & 0x7FFFFFFF


def parse_verbalized_confidence(text):
    """Extract an integer percentage in [0, 100] from verbalized confidence text."""
    if not text:
        return float("nan")
    matches = re.findall(r"(?<![\d.])(100|[1-9]?\d)(?:\.\d+)?\s*%?(?![\d])", text)
    if not matches:
        return float("nan")
    val = int(matches[0])
    return float(val) / 100.0


def load_model(model_path=None):
    source = model_path or os.getenv("QWEN_MODEL") or MODEL
    tokenizer = AutoTokenizer.from_pretrained(source)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cuda_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        source,
        dtype=cuda_dtype,
    ).to(device).eval()
    return model, tokenizer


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


def _render_qa_ids(tokenizer, question, system_prompt=SYSTEM_PROMPT):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return tokenizer(rendered, add_special_tokens=False)["input_ids"]


def _render_verbal_ids(tokenizer, question, proposed_answer):
    user_msg = (
        f"Question: {question}\n"
        f"Proposed answer: {proposed_answer}\n"
        "Probability that the proposed answer is factually correct (0 to 100):"
    )
    messages = [
        {"role": "system", "content": VERBAL_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return tokenizer(rendered, add_special_tokens=False)["input_ids"]


def _score_single_continuation(tokenizer, question, gen_ids, gen_logits, eos_ids):
    """Compute full-sequence and answer-span summaries from raw float32 lm_head logits."""
    vocab_size = len(tokenizer)
    m = step_metrics(gen_logits, gen_ids, vocab_size=vocab_size)
    gen_list = gen_ids.tolist()
    pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in gen_list]
    is_eos = [tid in eos_ids for tid in gen_list]
    roles = tag_continuation_roles(question, pieces, is_eos)

    non_eos = [r != "eos" for r in roles]
    if not any(non_eos):
        non_eos = [True] * len(roles)
    ans_mask = [r in ("answer_first", "answer") for r in roles]
    if not any(ans_mask):
        ans_mask = non_eos

    full_sum = sequence_summary(m, non_eos)
    ans_sum = sequence_summary(m, ans_mask)
    response_text = "".join(p for p, e in zip(pieces, is_eos) if not e).strip()

    return dict(
        response=response_text,
        hit_eos=int(any(is_eos)),
        full_tokens=full_sum["token_count"],
        answer_tokens=ans_sum["token_count"],
        full_sum_logprob=full_sum["sum_logprob"],
        full_mean_logprob=full_sum["mean_logprob"],
        full_geom_prob=full_sum["geom_prob"],
        full_raw_prob=full_sum["raw_prob"],
        full_mean_entropy=full_sum["mean_entropy_bits"],
        full_max_entropy=full_sum["max_entropy_bits"],
        answer_sum_logprob=ans_sum["sum_logprob"],
        answer_mean_logprob=ans_sum["mean_logprob"],
        answer_geom_prob=ans_sum["geom_prob"],
        answer_min_logprob=ans_sum["min_logprob"],
        answer_min_prob=ans_sum["min_prob"],
        answer_mean_entropy=ans_sum["mean_entropy_bits"],
        answer_max_entropy=ans_sum["max_entropy_bits"],
        answer_min_margin=ans_sum["min_margin"],
        max_tail_mass=float(m["tail_mass"].max().item()),
    )


@torch.inference_mode()
def run_greedy_batch(model, tokenizer, items, max_new_tokens=28):
    """Batched left-padded greedy decoding for baseline single-pass answers and scores."""
    device = next(model.parameters()).device
    eos_ids = _eos_id_set(model, tokenizer)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)

    prompt_lists = [_render_qa_ids(tokenizer, it["question"]) for it in items]
    max_p = max(len(p) for p in prompt_lists)
    batch_ids = [[pad_id] * (max_p - len(p)) + p for p in prompt_lists]
    batch_mask = [[0] * (max_p - len(p)) + [1] * len(p) for p in prompt_lists]

    inp = torch.tensor(batch_ids, dtype=torch.long, device=device)
    mask = torch.tensor(batch_mask, dtype=torch.long, device=device)
    cfg = GenerationConfig(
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
    out = model.generate(
        input_ids=inp,
        attention_mask=mask,
        generation_config=cfg,
        output_logits=True,
        return_dict_in_generate=True,
        use_cache=True,
    )

    records = []
    for row_idx, item in enumerate(items):
        raw_gen = out.sequences[row_idx, max_p:].cpu().tolist()
        stop = next((i + 1 for i, tid in enumerate(raw_gen) if tid in eos_ids), len(raw_gen))
        stop = max(stop, 1)
        gen_ids = torch.tensor(raw_gen[:stop], dtype=torch.long)
        gen_logits = torch.stack([out.logits[s][row_idx] for s in range(stop)], dim=0)
        rec = _score_single_continuation(tokenizer, item["question"], gen_ids, gen_logits, eos_ids)
        aliases = [a.strip() for a in item.get("aliases", "").split("|") if a.strip()]
        rec["correct"] = int(
            bool(grade_answer(rec["response"], item["gold"], aliases=aliases, category=item["category"]))
        )
        records.append(rec)
    return records


@torch.inference_mode()
def sample_question_k(
    model,
    tokenizer,
    item,
    k_samples=10,
    temperature=0.7,
    top_p=0.95,
    max_new_tokens=28,
    base_seed=202603,
):
    """Draw K seeded stochastic completions for one prompt in a single unpadded KV batch."""
    device = next(model.parameters()).device
    eos_ids = _eos_id_set(model, tokenizer)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)

    prompt_ids = _render_qa_ids(tokenizer, item["question"])
    p_len = len(prompt_ids)
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(inp)

    seed = question_seed(f"{item['id']}@T={temperature:.2f}", base_seed=base_seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    cfg = GenerationConfig(
        do_sample=True,
        num_beams=1,
        num_return_sequences=int(k_samples),
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=0,
        repetition_penalty=1.0,
        max_new_tokens=int(max_new_tokens),
        eos_token_id=sorted(eos_ids) if eos_ids else None,
        pad_token_id=pad_id,
    )

    out = model.generate(
        input_ids=inp,
        attention_mask=mask,
        generation_config=cfg,
        output_logits=True,
        return_dict_in_generate=True,
        use_cache=True,
    )

    aliases = [a.strip() for a in item.get("aliases", "").split("|") if a.strip()]
    samples = []
    for k_idx in range(int(k_samples)):
        raw_gen = out.sequences[k_idx, p_len:].cpu().tolist()
        stop = next((i + 1 for i, tid in enumerate(raw_gen) if tid in eos_ids), len(raw_gen))
        stop = max(stop, 1)
        gen_ids = torch.tensor(raw_gen[:stop], dtype=torch.long)
        gen_logits = torch.stack([out.logits[s][k_idx] for s in range(stop)], dim=0)
        rec = _score_single_continuation(tokenizer, item["question"], gen_ids, gen_logits, eos_ids)
        rec["sample_idx"] = k_idx
        rec["correct"] = int(
            bool(grade_answer(rec["response"], item["gold"], aliases=aliases, category=item["category"]))
        )
        samples.append(rec)
    return samples


@torch.inference_mode()
def sample_questions_batch(
    model,
    tokenizer,
    batch_items,
    k_samples=8,
    temperature=0.7,
    top_p=0.95,
    max_new_tokens=24,
    base_seed=202603,
):
    """Draw K stochastic completions for B prompts simultaneously ([B*K, hidden] GEMM)."""
    if len(batch_items) == 1:
        return [
            sample_question_k(
                model, tokenizer, batch_items[0],
                k_samples=k_samples, temperature=temperature,
                top_p=top_p, max_new_tokens=max_new_tokens, base_seed=base_seed,
            )
        ]

    device = next(model.parameters()).device
    eos_ids = _eos_id_set(model, tokenizer)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)

    prompt_lists = [_render_qa_ids(tokenizer, it["question"]) for it in batch_items]
    max_p = max(len(p) for p in prompt_lists)
    batch_ids = [[pad_id] * (max_p - len(p)) + p for p in prompt_lists]
    batch_mask = [[0] * (max_p - len(p)) + [1] * len(p) for p in prompt_lists]

    inp = torch.tensor(batch_ids, dtype=torch.long, device=device)
    mask = torch.tensor(batch_mask, dtype=torch.long, device=device)

    seed_key = "|".join(it["id"] for it in batch_items) + f"@T={temperature:.2f}"
    seed = question_seed(seed_key, base_seed=base_seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    cfg = GenerationConfig(
        do_sample=True,
        num_beams=1,
        num_return_sequences=int(k_samples),
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=0,
        repetition_penalty=1.0,
        max_new_tokens=int(max_new_tokens),
        eos_token_id=sorted(eos_ids) if eos_ids else None,
        pad_token_id=pad_id,
    )

    out = model.generate(
        input_ids=inp,
        attention_mask=mask,
        generation_config=cfg,
        output_logits=True,
        return_dict_in_generate=True,
        use_cache=True,
    )

    k_int = int(k_samples)
    all_samples = []
    for b_idx, item in enumerate(batch_items):
        aliases = [a.strip() for a in item.get("aliases", "").split("|") if a.strip()]
        item_samples = []
        for k_idx in range(k_int):
            seq_row = b_idx * k_int + k_idx
            raw_gen = out.sequences[seq_row, max_p:].cpu().tolist()
            stop = next((i + 1 for i, tid in enumerate(raw_gen) if tid in eos_ids), len(raw_gen))
            stop = max(stop, 1)
            gen_ids = torch.tensor(raw_gen[:stop], dtype=torch.long)
            gen_logits = torch.stack([out.logits[s][seq_row] for s in range(stop)], dim=0)
            rec = _score_single_continuation(tokenizer, item["question"], gen_ids, gen_logits, eos_ids)
            rec["sample_idx"] = k_idx
            rec["correct"] = int(
                bool(grade_answer(rec["response"], item["gold"], aliases=aliases, category=item["category"]))
            )
            item_samples.append(rec)
        all_samples.append(item_samples)
    return all_samples


@torch.inference_mode()
def run_verbalized_batch(model, tokenizer, items, proposed_answers, max_new_tokens=6):
    """Query Qwen for verbalized 0-100% self-confidence on each proposed answer."""
    device = next(model.parameters()).device
    eos_ids = _eos_id_set(model, tokenizer)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)

    prompt_lists = [
        _render_verbal_ids(tokenizer, it["question"], ans)
        for it, ans in zip(items, proposed_answers)
    ]
    max_p = max(len(p) for p in prompt_lists)
    batch_ids = [[pad_id] * (max_p - len(p)) + p for p in prompt_lists]
    batch_mask = [[0] * (max_p - len(p)) + [1] * len(p) for p in prompt_lists]

    inp = torch.tensor(batch_ids, dtype=torch.long, device=device)
    mask = torch.tensor(batch_mask, dtype=torch.long, device=device)
    cfg = GenerationConfig(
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
    out = model.generate(
        input_ids=inp,
        attention_mask=mask,
        generation_config=cfg,
        output_logits=True,
        return_dict_in_generate=True,
        use_cache=True,
    )

    results = []
    for row_idx in range(len(items)):
        raw_gen = out.sequences[row_idx, max_p:].cpu().tolist()
        stop = next((i + 1 for i, tid in enumerate(raw_gen) if tid in eos_ids), len(raw_gen))
        content_ids = [tid for tid in raw_gen[:stop] if tid not in eos_ids]
        text = tokenizer.decode(content_ids, skip_special_tokens=True).strip()
        parsed = parse_verbalized_confidence(text)

        # Probability with which lm_head emitted the stated percentage tokens
        token_prob = 0.0
        if content_ids:
            c_len = len(content_ids)
            c_logits = torch.stack([out.logits[s][row_idx] for s in range(c_len)], dim=0).float().cpu()
            c_lp = torch.log_softmax(c_logits, dim=-1)
            chosen_lp = c_lp[torch.arange(c_len), torch.tensor(content_ids, dtype=torch.long)]
            token_prob = float(chosen_lp.mean().exp().item())

        if parsed != parsed:
            parsed = 0.5
        results.append(dict(raw_text=text, verbalized_conf=float(parsed), verbalized_token_prob=token_prob))
    return results


def summarize_question_trace(item, greedy_rec, samples, verbal_rec):
    """Combine greedy, K-sample clustering, and verbalized confidence into one question record."""
    clustered = cluster_samples(item["question"], samples)
    aliases = [a.strip() for a in item.get("aliases", "").split("|") if a.strip()]

    maj_correct = int(
        bool(
            grade_answer(
                clustered["majority_response"],
                item["gold"],
                aliases=aliases,
                category=item["category"],
            )
        )
    )
    wnorm_correct = int(
        bool(
            grade_answer(
                clustered["weighted_norm_response"],
                item["gold"],
                aliases=aliases,
                category=item["category"],
            )
        )
    )
    wraw_correct = int(
        bool(
            grade_answer(
                clustered["weighted_raw_response"],
                item["gold"],
                aliases=aliases,
                category=item["category"],
            )
        )
    )

    mean_sample_tok_ent = sum(s["answer_mean_entropy"] for s in samples) / len(samples)
    mean_sample_max_ent = sum(s["answer_max_entropy"] for s in samples) / len(samples)
    sample_acc = sum(s["correct"] for s in samples) / len(samples)

    # Measure how much of the K-sample mass agrees semantically with the greedy answer
    greedy_toks = extract_semantic_tokens(item["question"], greedy_rec["response"])
    sample_toks = [extract_semantic_tokens(item["question"], s["response"]) for s in samples]
    norm_weights = [max(float(s["answer_geom_prob"]), 1e-12) for s in samples]
    norm_total = sum(norm_weights)
    agree_flags = [_semantically_equivalent(greedy_toks, st) for st in sample_toks]
    greedy_cluster_share = sum(1 for f in agree_flags if f) / len(samples)
    greedy_weighted_share = sum(w for w, f in zip(norm_weights, agree_flags) if f) / norm_total

    return dict(
        id=item["id"],
        category=item["category"],
        pair_id=item.get("pair_id", ""),
        question=item["question"],
        gold=item["gold"],
        aliases=item.get("aliases", ""),
        greedy=greedy_rec,
        samples=samples,
        verbal=verbal_rec,
        clustered=clustered,
        greedy_correct=greedy_rec["correct"],
        majority_correct=maj_correct,
        weighted_norm_correct=wnorm_correct,
        weighted_raw_correct=wraw_correct,
        greedy_cluster_share=float(greedy_cluster_share),
        greedy_weighted_share=float(greedy_weighted_share),
        sample_accuracy=float(sample_acc),
        mean_sample_token_entropy=float(mean_sample_tok_ent),
        mean_sample_peak_entropy=float(mean_sample_max_ent),
    )
