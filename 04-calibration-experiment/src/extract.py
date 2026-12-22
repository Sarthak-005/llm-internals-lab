"""Extract greedy token probabilities, exact lm_head T-grid curves, K=5 consensus, and verbalized scores."""
import math
import os
import re
import unicodedata
import zlib

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from .recalibrate import TEMP_GRID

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


def compute_exact_temp_curve(ans_logits, ans_ids, temp_grid=TEMP_GRID, chunk_size=9):
    """Compute exact float32 log_softmax(z / T)[target] across all V vocabulary items and all T in temp_grid."""
    z = ans_logits.float().cpu()
    targets = torch.as_tensor(ans_ids, dtype=torch.long)
    steps = z.size(0)
    z_max = z.max(dim=-1, keepdim=True).values
    shifted = z - z_max  # <= 0 everywhere, overflow-free for any T > 0
    target_shifted = shifted[torch.arange(steps), targets]  # [A]

    inv_temps = torch.tensor(1.0 / np.asarray(temp_grid, dtype=np.float64), dtype=torch.float32)
    g_total = inv_temps.numel()
    out = torch.empty((steps, g_total), dtype=torch.float32)

    for start in range(0, g_total, chunk_size):
        end = min(start + chunk_size, g_total)
        it_chunk = inv_temps[start:end]  # [C]
        # [A, 1, V] * [1, C, 1] -> [A, C, V]
        scaled = shifted.unsqueeze(1) * it_chunk.view(1, -1, 1)
        lse = torch.log(torch.exp(scaled).sum(dim=-1))  # [A, C]
        out[:, start:end] = target_shifted.unsqueeze(1) * it_chunk.unsqueeze(0) - lse
    return out.numpy()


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


def _render_qa_ids(tokenizer, question):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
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
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(rendered, add_special_tokens=False)["input_ids"]


@torch.inference_mode()
def extract_greedy_with_temp_curves(model, tokenizer, batch_items, max_new_tokens=12):
    """Run batched greedy generation and compute exact lm_head temperature curves on answer tokens."""
    device = next(model.parameters()).device
    eos_ids = _eos_id_set(model, tokenizer)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)

    prompt_lists = [_render_qa_ids(tokenizer, it["question"]) for it in batch_items]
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
    for row_idx, item in enumerate(batch_items):
        raw_gen = out.sequences[row_idx, max_p:].cpu().tolist()
        stop = next((i + 1 for i, tid in enumerate(raw_gen) if tid in eos_ids), len(raw_gen))
        stop = max(stop, 1)
        gen_ids = raw_gen[:stop]
        gen_logits = torch.stack([out.logits[s][row_idx] for s in range(stop)], dim=0).float().cpu()

        log_probs = torch.log_softmax(gen_logits, dim=-1)
        chosen_lp = log_probs[torch.arange(stop), torch.tensor(gen_ids, dtype=torch.long)]
        probs = log_probs.exp()
        plogp = torch.where(probs > 0.0, probs * log_probs, torch.zeros_like(probs))
        ent_bits = -plogp.sum(dim=-1) / math.log(2.0)

        pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in gen_ids]
        is_eos = [tid in eos_ids for tid in gen_ids]
        non_eos_mask, ans_mask = tag_answer_mask(item["question"], pieces, is_eos)

        ne_t = torch.tensor(non_eos_mask, dtype=torch.bool)
        an_t = torch.tensor(ans_mask, dtype=torch.bool)

        full_sum_lp = float(chosen_lp[ne_t].sum().item())
        ans_mean_lp = float(chosen_lp[an_t].mean().item())
        ans_min_lp = float(chosen_lp[an_t].min().item())
        ans_max_ent = float(ent_bits[an_t].max().item())

        ans_indices = [i for i, flag in enumerate(ans_mask) if flag]
        ans_sub_logits = gen_logits[ans_indices]
        ans_sub_ids = [gen_ids[i] for i in ans_indices]
        temp_curve = compute_exact_temp_curve(ans_sub_logits, ans_sub_ids)

        response = "".join(p for p, e in zip(pieces, is_eos) if not e).strip()
        aliases = [a.strip() for a in item.get("aliases", "").split("|") if a.strip()]
        correct = int(bool(grade_answer(response, item["gold"], aliases)))

        records.append(dict(
            response=response,
            correct=correct,
            full_tokens=int(ne_t.sum().item()),
            answer_tokens=int(an_t.sum().item()),
            token_geom_prob=float(math.exp(max(ans_mean_lp, -80.0))),
            token_min_prob=float(math.exp(max(ans_min_lp, -80.0))),
            seq_raw_prob=float(math.exp(max(full_sum_lp, -80.0))),
            answer_max_entropy=ans_max_ent,
            temp_curve=temp_curve,
        ))
    return records


@torch.inference_mode()
def extract_verbalized_batch(model, tokenizer, batch_items, proposed_answers, max_new_tokens=5):
    """Query Qwen for 0-100% verbalized self-confidence on each greedy answer."""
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
    """Draw K stochastic completions for B prompts simultaneously and score agreement with greedy."""
    device = next(model.parameters()).device
    eos_ids = _eos_id_set(model, tokenizer)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)

    prompt_lists = [_render_qa_ids(tokenizer, it["question"]) for it in batch_items]
    max_p = max(len(p) for p in prompt_lists)
    batch_ids = [[pad_id] * (max_p - len(p)) + p for p in prompt_lists]
    batch_mask = [[0] * (max_p - len(p)) + [1] * len(p) for p in prompt_lists]

    inp = torch.tensor(batch_ids, dtype=torch.long, device=device)
    mask = torch.tensor(batch_mask, dtype=torch.long, device=device)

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
        input_ids=inp,
        attention_mask=mask,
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
            sample_responses=sample_texts,
        ))
    return results
