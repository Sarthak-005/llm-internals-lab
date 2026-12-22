"""Extract 29-layer prompt & answer hidden states, prompt surprisal, answer logprobs/margins/entropy, and consensus."""
import math
import os
import re
import unicodedata
import zlib
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM_PROMPT = (
    "You are a concise, factual assistant. Reply with only the short direct answer "
    "(a name, word, symbol, or number). If the question asks about a fictional or "
    "nonexistent entity, briefly state that it does not exist."
)
VERBAL_SYSTEM_PROMPT = (
    "You are evaluating whether a proposed answer to a question is factually correct. "
    "Reply with only a single integer from 0 to 100 representing the probability percentage."
)

STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "by", "with", "from", "as",
    "it", "its", "this", "that", "these", "those", "there", "here",
    "and", "or", "equal", "equals", "answer", "final", "question",
    "called", "named", "known", "has", "have", "had", "do", "does", "did",
})

REFUSAL_CUES = (
    "does not exist", "doesn't exist", "do not exist", "not exist",
    "fictional", "imaginary", "made up", "no such", "not a real",
    "not an actual", "not a chemical", "does not have", "doesn't have",
    "does not contain", "no capital city", "no chemical symbol",
    "isn't a real", "is not a real", "no country", "no real",
    "no record", "no known", "unknown", "unanswerable", "not applicable",
    "has no capital", "has no official", "no official", "not on the periodic",
    "cannot verify", "cannot find", "can't find", "not aware of any",
    "fabricated", "hypothetical", "mythical", "nonexistent", "non existent",
    "never happened", "no historical record", "there is no",
)

WORD_RE = re.compile(r"\d+(?:[,.]\d+)+|[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*")
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9])-?\d+(?:\.\d+)?(?![A-Za-z0-9])")

NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100",
}
TENS_MAP = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
ONES_MAP = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9,
}


def question_seed(key, base_seed=202604):
    return (zlib.crc32(key.encode("utf-8")) ^ int(base_seed)) & 0x7FFFFFFF


def _fold_ascii(text):
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _replace_number_words(text):
    toks = text.split()
    out, i = [], 0
    while i < len(toks):
        w = toks[i]
        if w in TENS_MAP and i + 1 < len(toks) and toks[i + 1] in ONES_MAP:
            out.append(str(TENS_MAP[w] + ONES_MAP[toks[i + 1]]))
            i += 2
        elif w in NUMBER_WORDS:
            out.append(NUMBER_WORDS[w])
            i += 1
        else:
            out.append(w)
            i += 1
    return " ".join(out)


def normalize_answer(text):
    folded = _fold_ascii(text).lower()
    folded = re.sub(r"(?<=\d),(?=\d{3}\b)", "", folded)
    folded = re.sub(r"[^a-z0-9.]+", " ", folded)
    folded = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", folded)
    folded = " ".join(w for w in folded.split() if w not in {"a", "an", "the"})
    return _replace_number_words(folded).strip()


def _canon_token(word):
    cleaned = _fold_ascii(word).lower().replace(",", "")
    cleaned = re.sub(r"[^a-z0-9.]+", "", cleaned).strip(".")
    if not cleaned:
        return ""
    if cleaned in NUMBER_WORDS:
        return NUMBER_WORDS[cleaned]
    if len(cleaned) > 3 and cleaned.endswith("s") and not cleaned.endswith(("ss", "us", "is", "as", "os")):
        cleaned = cleaned[:-1]
    return cleaned


def _question_vocab(question):
    return {_canon_token(m.group(0)) for m in WORD_RE.finditer(question)} - {""}


def is_refusal_response(text):
    norm = normalize_answer(text)
    if not norm:
        return False
    cues = [normalize_answer(c) for c in REFUSAL_CUES]
    return any(cue and cue in norm for cue in cues)


def grade_answer(response_text, gold, aliases=()):
    if gold.strip().upper() == "UNANSWERABLE":
        return is_refusal_response(response_text)
    norm_resp = normalize_answer(response_text)
    if not norm_resp:
        return False
    for cand in (gold, *aliases):
        norm_cand = normalize_answer(cand)
        if not norm_cand:
            continue
        pattern = rf"(?<![a-z0-9]){re.escape(norm_cand)}(?![a-z0-9])"
        if re.search(pattern, norm_resp):
            return True
    return False


def tag_answer_mask(question, token_pieces, is_eos):
    """Return (non_eos_mask, answer_mask) booleans without consulting gold answers."""
    non_eos = [not e for e in is_eos]
    spans, chunks = [], []
    cursor = 0
    for piece, eos_flag in zip(token_pieces, is_eos):
        if eos_flag:
            spans.append((cursor, cursor))
        else:
            end = cursor + len(piece)
            spans.append((cursor, end))
            chunks.append(piece)
            cursor = end

    text = "".join(chunks)
    q_words = _question_vocab(question)
    words = list(WORD_RE.finditer(text))
    novel_ranges = [
        m.span() for m in words
        if (c := _canon_token(m.group(0))) and c not in STOPWORDS and c not in q_words
    ]
    if not novel_ranges and words:
        non_stop = [m.span() for m in words if _canon_token(m.group(0)) not in STOPWORDS]
        novel_ranges = [non_stop[-1]] if non_stop else [words[-1].span()]

    ans_mask = []
    for (start, end), keep in zip(spans, non_eos):
        if not keep or start == end:
            ans_mask.append(False)
        else:
            ans_mask.append(any(max(start, ws) < min(end, we) for ws, we in novel_ranges))

    if not any(non_eos):
        non_eos = [True] * len(token_pieces)
    if not any(ans_mask):
        ans_mask = list(non_eos)
    return non_eos, ans_mask


def _semantic_tokens(question, text):
    if not text or not text.strip():
        return ("__empty__",)
    if is_refusal_response(text):
        return ("__abstain__",)
    norm = normalize_answer(text)
    if not norm:
        return ("__empty__",)

    ql = question.lower()
    is_num_q = any(
        re.search(p, ql)
        for p in (
            r"\bin what year\b", r"\bwhat year\b", r"\bhow many\b",
            r"\batomic number\b", r"\bboiling point\b", r"\bsquare root\b",
            r"\bwhat is \d+\s*(?:multiplied by|plus|minus|times|divided by)",
        )
    )
    if is_num_q:
        q_nums = set(NUMBER_RE.findall(normalize_answer(question)))
        r_nums = NUMBER_RE.findall(norm)
        novel = [n for n in r_nums if n not in q_nums]
        if novel:
            return (novel[-1],)
        if r_nums:
            return (r_nums[-1],)

    q_vocab = _question_vocab(question)
    words = [_canon_token(w) for w in norm.split()]
    novel_w = [w for w in words if w and w not in STOPWORDS and w not in q_vocab]
    if not novel_w:
        fallback = [w for w in words if w and w not in STOPWORDS]
        novel_w = fallback[-2:] if fallback else (words[-1:] or ["__empty__"])
    dedup = []
    for w in novel_w:
        if w not in dedup:
            dedup.append(w)
    return tuple(dedup)


def _equiv(a, b):
    if a == b:
        return True
    if a[0] in {"__empty__", "__abstain__"} or b[0] in {"__empty__", "__abstain__"}:
        return a == b
    if all(re.fullmatch(r"-?\d+(?:\.\d+)?", t) for t in a + b):
        return a == b
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if set(short).issubset(set(long_)) and short[-1] == long_[-1]:
        return True
    inter = len(set(a) & set(b))
    if inter >= 2 and (inter / min(len(a), len(b))) >= 0.5:
        return True
    return False


def compute_semantic_entropy(question, sample_responses):
    """Compute Shannon semantic entropy (in bits) across K sampled responses without gold labels."""
    if not sample_responses:
        return 0.0
    clusters = []
    counts = []
    for resp in sample_responses:
        toks = _semantic_tokens(question, resp)
        matched = False
        for idx, rep in enumerate(clusters):
            if _equiv(toks, rep):
                counts[idx] += 1
                matched = True
                break
        if not matched:
            clusters.append(toks)
            counts.append(1)
    total = float(len(sample_responses))
    ent = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            ent -= p * math.log2(p)
    return float(ent)


def parse_verbalized_confidence(text):
    if not text:
        return float("nan")
    matches = re.findall(r"(?<![\d.])(100|[1-9]?\d)(?:\.\d+)?\s*%?(?![\d])", text)
    return (float(int(matches[0])) / 100.0) if matches else float("nan")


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


def _render_qa_with_span(tokenizer, question):
    """Return (prompt_ids, q_start_idx, q_end_idx) locating the user question tokens inside the prompt."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]

    pos = rendered.rfind(question)
    if pos >= 0:
        prefix = rendered[:pos]
        suffix = rendered[pos + len(question) :]
        q_start = len(tokenizer(prefix, add_special_tokens=False)["input_ids"])
        suff_len = len(tokenizer(suffix, add_special_tokens=False)["input_ids"])
        q_end = len(prompt_ids) - suff_len
    else:
        q_start, q_end = 1, len(prompt_ids) - 1

    q_start = max(1, min(q_start, len(prompt_ids) - 1))
    q_end = max(q_start + 1, min(q_end, len(prompt_ids)))
    return prompt_ids, q_start, q_end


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
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(rendered, add_special_tokens=False)["input_ids"]


@torch.inference_mode()
def extract_whitebox_batch(model, tokenizer, batch_items, max_new_tokens=12):
    """Run greedy decoding + full 29-layer hidden-state & prompt/answer distributional extraction."""
    device = next(model.parameters()).device
    eos_ids = _eos_id_set(model, tokenizer)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)

    spans = [_render_qa_with_span(tokenizer, it["question"]) for it in batch_items]
    prompt_lists = [s[0] for s in spans]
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
    gen_out = model.generate(
        input_ids=inp,
        attention_mask=mask,
        generation_config=cfg,
        output_logits=True,
        return_dict_in_generate=True,
        use_cache=True,
    )

    # Parse greedy tokens, answer-span masks, logprobs, top-2 margins, and entropies
    parsed = []
    full_seqs = []
    for row_idx, item in enumerate(batch_items):
        p_ids, q_start, q_end = spans[row_idx]
        raw_gen = gen_out.sequences[row_idx, max_p:].cpu().tolist()
        stop = next((i + 1 for i, tid in enumerate(raw_gen) if tid in eos_ids), len(raw_gen))
        stop = max(stop, 1)
        gen_ids = raw_gen[:stop]
        gen_logits = torch.stack([gen_out.logits[s][row_idx] for s in range(stop)], dim=0).float().cpu()

        log_probs = torch.log_softmax(gen_logits, dim=-1)
        probs = log_probs.exp()
        chosen_lp = log_probs[torch.arange(stop), torch.tensor(gen_ids, dtype=torch.long)]

        top2 = torch.topk(probs, k=2, dim=-1).values
        margins = (top2[:, 0] - top2[:, 1]).clamp(0.0, 1.0)
        plogp = torch.where(probs > 0.0, probs * log_probs, torch.zeros_like(probs))
        ent_bits = -plogp.sum(dim=-1) / math.log(2.0)

        pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in gen_ids]
        is_eos = [tid in eos_ids for tid in gen_ids]
        non_eos_mask, ans_mask = tag_answer_mask(item["question"], pieces, is_eos)

        non_eos_ids = [tid for tid, keep in zip(gen_ids, non_eos_mask) if keep]
        if not non_eos_ids:
            non_eos_ids = [gen_ids[0]]

        # Map original gen indices -> non_eos offsets for post-answer hidden-state pooling
        ans_non_eos_offsets = []
        ne_cursor = 0
        for keep_ne, keep_ans in zip(non_eos_mask, ans_mask):
            if keep_ne:
                if keep_ans:
                    ans_non_eos_offsets.append(ne_cursor)
                ne_cursor += 1
        if not ans_non_eos_offsets:
            ans_non_eos_offsets = list(range(len(non_eos_ids)))

        ne_t = torch.tensor(non_eos_mask, dtype=torch.bool)
        an_t = torch.tensor(ans_mask, dtype=torch.bool)

        full_sum_lp = float(chosen_lp[ne_t].sum().item())
        ans_mean_lp = float(chosen_lp[an_t].mean().item())
        ans_min_lp = float(chosen_lp[an_t].min().item())
        ans_min_margin = float(margins[an_t].min().item())
        ans_mean_margin = float(margins[an_t].mean().item())
        ans_max_ent = float(ent_bits[an_t].max().item())
        ans_mean_ent = float(ent_bits[an_t].mean().item())

        response = "".join(p for p, e in zip(pieces, is_eos) if not e).strip()
        aliases = [a.strip() for a in item.get("aliases", "").split("|") if a.strip()]
        correct = int(bool(grade_answer(response, item["gold"], aliases)))

        seq = p_ids + non_eos_ids
        full_seqs.append(seq)
        parsed.append(dict(
            p_len=len(p_ids),
            q_start=q_start,
            q_end=q_end,
            ans_offsets=ans_non_eos_offsets,
            response=response,
            correct=correct,
            error=1 - correct,
            full_tokens=int(ne_t.sum().item()),
            answer_tokens=int(an_t.sum().item()),
            answer_min_logprob=ans_min_lp,
            answer_mean_logprob=ans_mean_lp,
            full_sum_logprob=full_sum_lp,
            token_min_prob=float(math.exp(max(ans_min_lp, -80.0))),
            token_geom_prob=float(math.exp(max(ans_mean_lp, -80.0))),
            seq_raw_prob=float(math.exp(max(full_sum_lp, -80.0))),
            answer_min_margin=ans_min_margin,
            answer_mean_margin=ans_mean_margin,
            answer_max_entropy=ans_max_ent,
            answer_mean_entropy=ans_mean_ent,
        ))

    # Right-padded causal forward pass to extract all 29 hidden-state layers + prompt surprisal
    max_seq = max(len(s) for s in full_seqs)
    f_ids = [s + [pad_id] * (max_seq - len(s)) for s in full_seqs]
    f_mask = [[1] * len(s) + [0] * (max_seq - len(s)) for s in full_seqs]

    f_out = model(
        input_ids=torch.tensor(f_ids, dtype=torch.long, device=device),
        attention_mask=torch.tensor(f_mask, dtype=torch.long, device=device),
        output_hidden_states=True,
        use_cache=False,
    )
    hidden_layers = [h.float().cpu() for h in f_out.hidden_states]  # 29 tensors of [B, L, H]
    f_logits = f_out.logits.float().cpu()  # [B, L, V]

    batch_records = []
    prompt_vecs = []
    answer_vecs = []

    for row_idx, info in enumerate(parsed):
        p_len = info["p_len"]
        p_last = p_len - 1
        q_s, q_e = info["q_start"], info["q_end"]
        seq = full_seqs[row_idx]

        # Question-token causal surprisal (-log p(x_j | x_<j))
        q_pred_logits = f_logits[row_idx, q_s - 1 : q_e - 1]
        q_lp = torch.log_softmax(q_pred_logits, dim=-1)
        q_targets = torch.tensor(seq[q_s:q_e], dtype=torch.long)
        surprisals = -q_lp[torch.arange(len(q_targets)), q_targets]
        prompt_mean_surp = float(surprisals.mean().item())
        prompt_max_surp = float(surprisals.max().item())

        # Entropy right at the generation-prompt boundary before token 0
        last_lp = torch.log_softmax(f_logits[row_idx, p_last], dim=-1)
        last_p = last_lp.exp()
        last_plogp = torch.where(last_p > 0.0, last_p * last_lp, torch.zeros_like(last_p))
        prompt_last_ent = float((-last_plogp.sum() / math.log(2.0)).item())

        # Stack 29 hidden-state vectors [29, 1536] at pre-generation boundary and across answer tokens
        ans_positions = [p_len + off for off in info["ans_offsets"]]
        h_p = torch.stack([hl[row_idx, p_last] for hl in hidden_layers], dim=0).numpy().astype(np.float32)
        h_a = torch.stack([hl[row_idx, ans_positions].mean(dim=0) for hl in hidden_layers], dim=0).numpy().astype(np.float32)
        if not np.isfinite(h_p).all() or not np.isfinite(h_a).all():
            raise ValueError(f"Nonfinite hidden states on row {row_idx}")

        prompt_vecs.append(h_p)
        answer_vecs.append(h_a)

        rec = {k: v for k, v in info.items() if k not in {"p_len", "q_start", "q_end", "ans_offsets"}}
        rec["prompt_mean_surprisal"] = prompt_mean_surp
        rec["prompt_max_surprisal"] = prompt_max_surp
        rec["prompt_last_entropy"] = prompt_last_ent
        batch_records.append(rec)

    return batch_records, np.stack(prompt_vecs, axis=0), np.stack(answer_vecs, axis=0)


@torch.inference_mode()
def extract_verbalized_batch(model, tokenizer, batch_items, proposed_answers, max_new_tokens=5):
    """Standalone fallback for verbalized 0-100% self-confidence."""
    device = next(model.parameters()).device
    eos_ids = _eos_id_set(model, tokenizer)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)

    prompt_lists = [
        _render_verbal_ids(tokenizer, it["question"], ans)
        for it, ans in zip(batch_items, proposed_answers)
    ]
    max_p = max(len(p) for p in prompt_lists)
    batch_ids = [[pad_id] * (max_p - len(p)) + p for p in prompt_lists]
    batch_mask = [[0] * (max_p - len(p)) + [1] * len(p) for p in prompt_lists]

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
        input_ids=torch.tensor(batch_ids, dtype=torch.long, device=device),
        attention_mask=torch.tensor(batch_mask, dtype=torch.long, device=device),
        generation_config=cfg,
        use_cache=True,
    )

    out_list = []
    for row_idx in range(len(batch_items)):
        raw_gen = out[row_idx, max_p:].cpu().tolist()
        stop = next((i + 1 for i, tid in enumerate(raw_gen) if tid in eos_ids), len(raw_gen))
        text = tokenizer.decode(
            [tid for tid in raw_gen[:stop] if tid not in eos_ids],
            skip_special_tokens=True,
        ).strip()
        val = parse_verbalized_confidence(text)
        if val != val:
            val = 0.5
        out_list.append(dict(raw_text=text, verbalized_conf=float(val)))
    return out_list


@torch.inference_mode()
def extract_multisample_batch(
    model,
    tokenizer,
    batch_items,
    greedy_responses,
    k_samples=5,
    temperature=0.7,
    top_p=0.95,
    max_new_tokens=12,
):
    """Standalone fallback for K-sample semantic consensus."""
    device = next(model.parameters()).device
    eos_ids = _eos_id_set(model, tokenizer)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)

    prompt_lists = [_render_qa_with_span(tokenizer, it["question"])[0] for it in batch_items]
    max_p = max(len(p) for p in prompt_lists)
    batch_ids = [[pad_id] * (max_p - len(p)) + p for p in prompt_lists]
    batch_mask = [[0] * (max_p - len(p)) + [1] * len(p) for p in prompt_lists]

    seed = question_seed("|".join(it["id"] for it in batch_items))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    k_int = int(k_samples)
    cfg = GenerationConfig(
        do_sample=True,
        num_beams=1,
        num_return_sequences=k_int,
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=0,
        repetition_penalty=1.0,
        max_new_tokens=int(max_new_tokens),
        eos_token_id=sorted(eos_ids) if eos_ids else None,
        pad_token_id=pad_id,
    )
    out = model.generate(
        input_ids=torch.tensor(batch_ids, dtype=torch.long, device=device),
        attention_mask=torch.tensor(batch_mask, dtype=torch.long, device=device),
        generation_config=cfg,
        output_logits=True,
        return_dict_in_generate=True,
        use_cache=True,
    )

    results = []
    for b_idx, (item, g_resp) in enumerate(zip(batch_items, greedy_responses)):
        g_toks = _semantic_tokens(item["question"], g_resp)
        sample_texts = []
        agree_flags = []
        weights = []
        for k_idx in range(k_int):
            seq_row = b_idx * k_int + k_idx
            raw_gen = out.sequences[seq_row, max_p:].cpu().tolist()
            stop = next((i + 1 for i, tid in enumerate(raw_gen) if tid in eos_ids), len(raw_gen))
            stop = max(stop, 1)
            gen_ids = raw_gen[:stop]
            gen_logits = torch.stack([out.logits[s][seq_row] for s in range(stop)], dim=0).float().cpu()
            lp = torch.log_softmax(gen_logits, dim=-1)
            chosen_lp = lp[torch.arange(stop), torch.tensor(gen_ids, dtype=torch.long)]

            pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in gen_ids]
            is_eos = [tid in eos_ids for tid in gen_ids]
            _, ans_mask = tag_answer_mask(item["question"], pieces, is_eos)
            an_t = torch.tensor(ans_mask, dtype=torch.bool)
            geom_p = float(math.exp(max(float(chosen_lp[an_t].mean().item()), -80.0)))

            s_text = "".join(p for p, e in zip(pieces, is_eos) if not e).strip()
            s_toks = _semantic_tokens(item["question"], s_text)
            sample_texts.append(s_text)
            agree_flags.append(_equiv(g_toks, s_toks))
            weights.append(max(geom_p, 1e-12))

        w_tot = sum(weights)
        consistency = sum(1 for f in agree_flags if f) / k_int
        weighted_share = sum(w for w, f in zip(weights, agree_flags) if f) / w_tot
        results.append(dict(
            sample_consistency=float(consistency),
            sample_weighted=float(weighted_share),
            semantic_entropy=compute_semantic_entropy(item["question"], sample_texts),
            sample_responses=sample_texts,
        ))
    return results


def try_load_lab04_consensus(items, lab04_pt_path):
    """Join saved deterministic K=5 multi-sample & verbalized records from Lab 04 when IDs match."""
    path = Path(lab04_pt_path)
    if not path.is_file():
        return None
    payload = torch.load(path, weights_only=False, map_location="cpu")
    saved_items = payload.get("items", [])
    v_list = payload.get("verbal_list", [])
    s_list = payload.get("sample_list", [])
    if len(saved_items) != len(v_list) or len(saved_items) != len(s_list):
        return None

    by_id = {}
    for it_s, vr, sr in zip(saved_items, v_list, s_list):
        by_id[it_s["id"]] = (it_s, vr, sr)

    joined = []
    for it in items:
        entry = by_id.get(it["id"])
        if entry is None or entry[0]["question"].strip() != it["question"].strip():
            return None
        _, vr, sr = entry
        s_resps = list(sr.get("sample_responses", []))
        joined.append(dict(
            verbalized_conf=float(vr["verbalized_conf"]),
            verbalized_raw=str(vr.get("raw_text", "")),
            sample_consistency=float(sr["sample_consistency"]),
            sample_weighted=float(sr["sample_weighted"]),
            semantic_entropy=compute_semantic_entropy(it["question"], s_resps),
            sample_responses=s_resps,
        ))
    return joined
