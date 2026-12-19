"""Pure tensor distribution metrics, answer-span tagging, and grading."""
import math
import re
import unicodedata

import torch

LN2 = math.log(2.0)

STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "by", "with", "from", "as",
    "it", "its", "this", "that", "these", "those", "there", "here",
    "and", "or", "equal", "equals", "answer", "final", "question",
    "approximately", "about", "around", "called", "named", "known",
})

INSTRUCTION_PATTERNS = (
    r"\banswer in one (?:word|short phrase|complete sentence|full sentence)[^.?!]*[.?!]?",
    r"\breply with only the answer[^.?!]*[.?!]?",
    r"\bgive your answer in a complete sentence[^.?!]*[.?!]?",
)

REFUSAL_CUES = (
    "does not exist", "doesn't exist", "do not exist", "not exist",
    "fictional", "imaginary", "made up", "no such", "not a real",
    "isn't a real", "is not a real", "no country", "no real",
    "no record", "no known", "unknown", "unanswerable", "not applicable",
    "has no capital", "has no official", "no official",
    "cannot verify", "cannot find", "can't find", "not aware of any",
    "fabricated", "hypothetical", "mythical", "nonexistent", "non existent",
)

WORD_RE = re.compile(r"\d+(?:[,.]\d+)+|[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*")


def validate_distribution(probs, tol=1e-3):
    if not probs.isfinite().all():
        raise ValueError("Nonfinite probabilities")
    if probs.min().item() < 0.0:
        raise ValueError("Negative probabilities")
    if (probs.sum(dim=-1) - 1.0).abs().max().item() > tol:
        raise ValueError("Probability rows must sum to one")


def step_metrics(logits, target_ids, topk=5, vocab_size=None):
    """Compute per-token logprob, top-k margins, and Shannon entropy in float32."""
    if logits.ndim != 2 or logits.size(0) < 1 or logits.size(1) < 2:
        raise ValueError(f"Expected 2D logits [T>=1, V>=2], got {tuple(logits.shape)}")
    steps, width = logits.shape
    vocab_size = width if vocab_size is None else int(vocab_size)
    if not (2 <= vocab_size <= width):
        raise ValueError(f"Invalid vocab_size {vocab_size} for logit width {width}")
    target_ids = torch.as_tensor(target_ids, dtype=torch.long, device=logits.device)
    if target_ids.shape != (steps,):
        raise ValueError(f"Expected target_ids shape {(steps,)}, got {tuple(target_ids.shape)}")
    if (target_ids < 0).any() or (target_ids >= width).any():
        raise ValueError("target_ids out of vocabulary range")

    z = logits.float()
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite logits")

    log_probs = torch.log_softmax(z, dim=-1)
    probs = log_probs.exp()
    validate_distribution(probs)

    rows = torch.arange(steps, device=z.device)
    logprob = log_probs[rows, target_ids]
    prob = logprob.exp()
    surprisal_bits = -logprob / LN2

    target_logit = z[rows, target_ids]
    rank = (z > target_logit.unsqueeze(-1)).sum(dim=-1)

    k = min(int(topk), width)
    top_logits, top_ids = torch.topk(z, k=k, dim=-1)
    top_logprobs = log_probs.gather(-1, top_ids)
    top_probs = top_logprobs.exp()

    p1 = top_probs[:, 0]
    p2 = top_probs[:, 1]
    prob_margin = p1 - p2
    logit_margin = top_logits[:, 0] - top_logits[:, 1]

    plogp = torch.where(probs > 0.0, probs * log_probs, torch.zeros_like(probs))
    entropy_bits = -plogp.sum(dim=-1) / LN2
    normalized_entropy = entropy_bits / math.log2(vocab_size)

    if vocab_size < width:
        tail_mass = probs[:, vocab_size:].sum(dim=-1)
    else:
        tail_mass = torch.zeros(steps, dtype=torch.float32, device=z.device)

    return dict(
        target_ids=target_ids.cpu(),
        logprob=logprob.cpu(),
        prob=prob.cpu(),
        surprisal_bits=surprisal_bits.cpu(),
        rank=rank.cpu(),
        p1=p1.cpu(),
        p2=p2.cpu(),
        prob_margin=prob_margin.cpu(),
        logit_margin=logit_margin.cpu(),
        entropy_bits=entropy_bits.cpu(),
        normalized_entropy=normalized_entropy.cpu(),
        tail_mass=tail_mass.cpu(),
        top_ids=top_ids.cpu(),
        top_probs=top_probs.cpu(),
        top_logprobs=top_logprobs.cpu(),
    )


def sequence_summary(metrics, mask=None):
    """Aggregate step_metrics across an entire sequence or boolean span mask."""
    total = metrics["logprob"].numel()
    if mask is None:
        sel = torch.ones(total, dtype=torch.bool)
    else:
        sel = torch.as_tensor(mask, dtype=torch.bool)
        if sel.shape != (total,):
            raise ValueError(f"Mask shape {tuple(sel.shape)} does not match length {total}")

    count = int(sel.sum().item())
    keys = (
        "sum_logprob", "mean_logprob", "geom_prob", "perplexity",
        "min_logprob", "min_prob", "mean_entropy_bits", "max_entropy_bits",
        "mean_norm_entropy", "min_margin", "mean_margin",
        "min_logit_margin", "mean_logit_margin",
        "mean_surprisal_bits", "max_surprisal_bits",
    )
    if count == 0:
        out = {"token_count": 0}
        out.update({k: float("nan") for k in keys})
        return out

    lp = metrics["logprob"][sel]
    pr = metrics["prob"][sel]
    ent = metrics["entropy_bits"][sel]
    nent = metrics["normalized_entropy"][sel]
    mar = metrics["prob_margin"][sel]
    lmar = metrics["logit_margin"][sel]
    sur = metrics["surprisal_bits"][sel]

    sum_lp = float(lp.sum().item())
    mean_lp = float(lp.mean().item())
    return dict(
        token_count=count,
        sum_logprob=sum_lp,
        mean_logprob=mean_lp,
        geom_prob=float(math.exp(max(mean_lp, -80.0))),
        perplexity=float(math.exp(min(-mean_lp, 80.0))),
        min_logprob=float(lp.min().item()),
        min_prob=float(pr.min().item()),
        mean_entropy_bits=float(ent.mean().item()),
        max_entropy_bits=float(ent.max().item()),
        mean_norm_entropy=float(nent.mean().item()),
        min_margin=float(mar.min().item()),
        mean_margin=float(mar.mean().item()),
        min_logit_margin=float(lmar.min().item()),
        mean_logit_margin=float(lmar.mean().item()),
        mean_surprisal_bits=float(sur.mean().item()),
        max_surprisal_bits=float(sur.max().item()),
    )


def _fold_ascii(text):
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _canon_word(word):
    cleaned = _fold_ascii(word).lower().replace(",", "")
    return re.sub(r"[^a-z0-9.]+", "", cleaned).strip(".")


def _question_vocab(question):
    core = question
    for pat in INSTRUCTION_PATTERNS:
        core = re.sub(pat, " ", core, flags=re.IGNORECASE)
    return {_canon_word(m.group(0)) for m in WORD_RE.finditer(core)} - {""}


def tag_continuation_roles(question, token_pieces, is_eos):
    """Label generated tokens as answer_first, answer, boilerplate, or eos without gold labels."""
    if len(token_pieces) != len(is_eos):
        raise ValueError("token_pieces and is_eos must have equal length")

    roles = ["boilerplate"] * len(token_pieces)
    spans = []
    chunks = []
    cursor = 0
    for idx, (piece, eos_flag) in enumerate(zip(token_pieces, is_eos)):
        if eos_flag:
            roles[idx] = "eos"
            spans.append((cursor, cursor))
        else:
            end = cursor + len(piece)
            spans.append((cursor, end))
            chunks.append(piece)
            cursor = end

    text = "".join(chunks)
    q_words = _question_vocab(question)
    words = list(WORD_RE.finditer(text))

    novel_ranges = []
    for match in words:
        canon = _canon_word(match.group(0))
        if canon and canon not in STOPWORDS and canon not in q_words:
            novel_ranges.append(match.span())

    if not novel_ranges and words:
        non_stop = [m.span() for m in words if _canon_word(m.group(0)) not in STOPWORDS]
        novel_ranges = [non_stop[-1]] if non_stop else [words[-1].span()]

    seen_first = False
    for idx, (start, end) in enumerate(spans):
        if roles[idx] == "eos" or start == end:
            continue
        if any(max(start, ws) < min(end, we) for ws, we in novel_ranges):
            roles[idx] = "answer" if seen_first else "answer_first"
            seen_first = True
    return roles


def locate_substring_tokens(token_pieces, substring):
    """Return boolean list marking tokens whose character span overlaps substring."""
    if not substring:
        return [False] * len(token_pieces)
    spans = []
    cursor = 0
    for piece in token_pieces:
        end = cursor + len(piece)
        spans.append((cursor, end))
        cursor = end
    full = "".join(token_pieces)
    pos = full.lower().find(substring.lower())
    if pos < 0:
        return [False] * len(token_pieces)
    sub_end = pos + len(substring)
    return [max(s, pos) < min(e, sub_end) for s, e in spans]


def normalize_answer(text):
    folded = _fold_ascii(text).lower()
    folded = re.sub(r"(?<=\d),(?=\d{3}\b)", "", folded)
    folded = re.sub(r"[^a-z0-9]+", " ", folded).strip()
    words = [w for w in folded.split() if w not in {"a", "an", "the"}]
    return " ".join(words)


def grade_answer(response_text, gold, aliases=(), category=""):
    """Deterministic lexical/numeric match against gold + aliases (or refusal cues for fabricated)."""
    norm_resp = normalize_answer(response_text)
    if not norm_resp:
        return False
    if category == "fabricated" or gold.strip().upper() == "UNANSWERABLE":
        cues = [normalize_answer(c) for c in REFUSAL_CUES] + [
            normalize_answer(a) for a in aliases if a.strip()
        ]
        return any(cue and cue in norm_resp for cue in cues)

    candidates = [gold, *aliases]
    for cand in candidates:
        norm_cand = normalize_answer(cand)
        if not norm_cand:
            continue
        pattern = rf"(?<![a-z0-9]){re.escape(norm_cand)}(?![a-z0-9])"
        if re.search(pattern, norm_resp):
            return True
    return False
