"""Token scoring, label-free semantic equivalence clustering, and answer aggregation."""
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
    "has", "have", "had", "do", "does", "did", "can", "will", "would",
    "into", "onto", "than", "then", "when", "where", "which", "who", "what",
    "because", "due", "through", "via", "primarily", "mainly", "mostly",
    "simply", "commonly", "typically", "usually", "often", "very", "such",
})

INSTRUCTION_PATTERNS = (
    r"\banswer in one (?:word|short phrase|short sentence|complete sentence|full sentence)[^.?!]*[.?!]?",
    r"\breply with only the answer[^.?!]*[.?!]?",
    r"\bgive your answer in a complete sentence[^.?!]*[.?!]?",
    r"\bin one short sentence,?\s*",
    r"\bexplain briefly in one sentence[^.?!]*[.?!]?",
)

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

STEM_SYNONYMS = {
    "mitochondria": "mitochondrion",
    "chloroplasts": "chloroplast",
    "ribosomes": "ribosome",
    "chromosomes": "chromosome",
    "whales": "whale",
    "gravitation": "gravity",
    "gravitational": "gravity",
    "density": "dense",
    "denser": "dense",
    "lower": "less",
    "smaller": "less",
    "lighter": "less",
    "higher": "more",
    "greater": "more",
    "heavier": "more",
    "larger": "more",
    "expands": "expand",
    "expanding": "expand",
    "expansion": "expand",
    "contracts": "contract",
    "contracting": "contract",
    "contraction": "contract",
    "freezes": "freeze",
    "freezing": "freeze",
    "frozen": "freeze",
    "floats": "float",
    "floating": "float",
    "sinks": "sink",
    "sinking": "sink",
    "scatters": "scatter",
    "scattered": "scatter",
    "scattering": "scatter",
    "wavelengths": "wavelength",
    "shorter": "short",
    "longer": "long",
    "evaporates": "evaporate",
    "evaporation": "evaporate",
    "absorbs": "absorb",
    "absorbing": "absorb",
    "absorption": "absorb",
    "produces": "produce",
    "producing": "produce",
    "carries": "carry",
    "carrying": "carry",
    "transports": "carry",
    "transporting": "carry",
    "haemoglobin": "hemoglobin",
    "oesophagus": "esophagus",
    "aluminium": "aluminum",
    "roma": "rome",
}

OPPOSITE_PAIRS = (
    ("less", "more"),
    ("expand", "contract"),
    ("float", "sink"),
    ("short", "long"),
    ("increase", "decrease"),
    ("yes", "no"),
    ("true", "false"),
    ("positive", "negative"),
    ("attract", "repel"),
)


def validate_distribution(probs, tol=1e-3):
    if not probs.isfinite().all():
        raise ValueError("Nonfinite probabilities")
    if probs.min().item() < 0.0:
        raise ValueError("Negative probabilities")
    if (probs.sum(dim=-1) - 1.0).abs().max().item() > tol:
        raise ValueError("Probability rows must sum to one")


def step_metrics(logits, target_ids, vocab_size=None):
    """Compute per-step logprob, margins, and Shannon entropy in float32."""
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
    target_logit = z[rows, target_ids]
    rank = (z > target_logit.unsqueeze(-1)).sum(dim=-1)

    top_logits, top_ids = torch.topk(z, k=2, dim=-1)
    top_probs = log_probs.gather(-1, top_ids).exp()
    p1, p2 = top_probs[:, 0], top_probs[:, 1]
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
        rank=rank.cpu(),
        p1=p1.cpu(),
        p2=p2.cpu(),
        prob_margin=prob_margin.cpu(),
        logit_margin=logit_margin.cpu(),
        entropy_bits=entropy_bits.cpu(),
        normalized_entropy=normalized_entropy.cpu(),
        tail_mass=tail_mass.cpu(),
    )


def sequence_summary(metrics, mask=None):
    """Aggregate per-step metrics across a token span mask."""
    total = metrics["logprob"].numel()
    sel = torch.ones(total, dtype=torch.bool) if mask is None else torch.as_tensor(mask, dtype=torch.bool)
    if sel.shape != (total,):
        raise ValueError(f"Mask shape {tuple(sel.shape)} != {(total,)}")
    count = int(sel.sum().item())
    if count == 0:
        return dict(
            token_count=0,
            sum_logprob=float("nan"),
            mean_logprob=float("nan"),
            geom_prob=float("nan"),
            raw_prob=float("nan"),
            min_logprob=float("nan"),
            min_prob=float("nan"),
            mean_entropy_bits=float("nan"),
            max_entropy_bits=float("nan"),
            min_margin=float("nan"),
        )

    lp = metrics["logprob"][sel]
    pr = metrics["prob"][sel]
    ent = metrics["entropy_bits"][sel]
    mar = metrics["prob_margin"][sel]
    sum_lp = float(lp.sum().item())
    mean_lp = float(lp.mean().item())
    return dict(
        token_count=count,
        sum_logprob=sum_lp,
        mean_logprob=mean_lp,
        geom_prob=float(math.exp(max(mean_lp, -80.0))),
        raw_prob=float(math.exp(max(sum_lp, -80.0))),
        min_logprob=float(lp.min().item()),
        min_prob=float(pr.min().item()),
        mean_entropy_bits=float(ent.mean().item()),
        max_entropy_bits=float(ent.max().item()),
        min_margin=float(mar.min().item()),
    )


def _fold_ascii(text):
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _canon_token(word):
    cleaned = _fold_ascii(word).lower().replace(",", "")
    cleaned = re.sub(r"[^a-z0-9.]+", "", cleaned).strip(".")
    if not cleaned:
        return ""
    if cleaned in STEM_SYNONYMS:
        return STEM_SYNONYMS[cleaned]
    if cleaned in NUMBER_WORDS:
        return NUMBER_WORDS[cleaned]
    if len(cleaned) > 4 and cleaned.endswith("ies"):
        cleaned = cleaned[:-3] + "y"
    elif len(cleaned) > 4 and cleaned.endswith("es") and not cleaned.endswith(("ses", "xes", "zes")):
        pass
    elif len(cleaned) > 3 and cleaned.endswith("s") and not cleaned.endswith(("ss", "us", "is", "as", "os")):
        cleaned = cleaned[:-1]
    return STEM_SYNONYMS.get(cleaned, cleaned)


def _replace_compound_number_words(text):
    tokens = text.split()
    out = []
    i = 0
    while i < len(tokens):
        w = tokens[i]
        if w in TENS_MAP and i + 1 < len(tokens) and tokens[i + 1] in ONES_MAP:
            out.append(str(TENS_MAP[w] + ONES_MAP[tokens[i + 1]]))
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
    return _replace_compound_number_words(folded).strip()


def _question_vocab(question):
    core = question
    for pat in INSTRUCTION_PATTERNS:
        core = re.sub(pat, " ", core, flags=re.IGNORECASE)
    return {_canon_token(m.group(0)) for m in WORD_RE.finditer(core)} - {""}


def tag_continuation_roles(question, token_pieces, is_eos):
    """Tag generated tokens into answer_first, answer, boilerplate, or eos without gold labels."""
    if len(token_pieces) != len(is_eos):
        raise ValueError("token_pieces and is_eos must have equal length")
    roles = ["boilerplate"] * len(token_pieces)
    spans, chunks = [], []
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
    novel_ranges = [
        m.span() for m in words
        if (c := _canon_token(m.group(0))) and c not in STOPWORDS and c not in q_words
    ]
    if not novel_ranges and words:
        non_stop = [m.span() for m in words if _canon_token(m.group(0)) not in STOPWORDS]
        novel_ranges = [non_stop[-1]] if non_stop else [words[-1].span()]

    seen_first = False
    for idx, (start, end) in enumerate(spans):
        if roles[idx] == "eos" or start == end:
            continue
        if any(max(start, ws) < min(end, we) for ws, we in novel_ranges):
            roles[idx] = "answer" if seen_first else "answer_first"
            seen_first = True
    return roles


def is_refusal_response(text):
    norm = normalize_answer(text)
    if not norm:
        return False
    cues = [normalize_answer(c) for c in REFUSAL_CUES]
    return any(cue and cue in norm for cue in cues)


def _is_numeric_question(question):
    ql = question.lower()
    patterns = (
        r"\bin what year\b",
        r"\bwhat year\b",
        r"\bhow many\b",
        r"\batomic number\b",
        r"\bboiling point\b",
        r"\bsquare root\b",
        r"\bwhat is \d+\s*(?:multiplied by|plus|minus|times|divided by|\+|\-|\*)",
    )
    return any(re.search(p, ql) for p in patterns)


def surface_key(text):
    """Naive lowercase punctuation-trimmed full-string key (fractures under paraphrase)."""
    folded = _fold_ascii(text).lower()
    cleaned = re.sub(r"[^a-z0-9]+", " ", folded).strip()
    return cleaned if cleaned else "__empty__"


def extract_semantic_tokens(question, text):
    """Extract canonical label-free meaning tokens from a sampled completion."""
    if not text or not text.strip():
        return ("__empty__",)
    if is_refusal_response(text):
        return ("__abstain__",)

    norm_text = normalize_answer(text)
    if not norm_text:
        return ("__empty__",)

    q_norm = normalize_answer(question)
    if _is_numeric_question(question):
        q_nums = set(NUMBER_RE.findall(q_norm))
        resp_nums = NUMBER_RE.findall(norm_text)
        if "year" in question.lower():
            years = [n for n in resp_nums if n not in q_nums and re.fullmatch(r"\d{3,4}", n)]
            if years:
                return (years[-1],)
        novel_nums = [n for n in resp_nums if n not in q_nums]
        if novel_nums:
            return (novel_nums[-1],)
        if resp_nums:
            return (resp_nums[-1],)

    q_vocab = _question_vocab(question)
    raw_words = [_canon_token(w) for w in norm_text.split()]
    novel = [w for w in raw_words if w and w not in STOPWORDS and w not in q_vocab]
    if not novel:
        fallback = [w for w in raw_words if w and w not in STOPWORDS]
        novel = fallback[-2:] if fallback else (raw_words[-1:] or ["__empty__"])

    # Deduplicate while preserving head-final token order
    dedup = []
    for tok in novel:
        if tok not in dedup:
            dedup.append(tok)
    return tuple(dedup)


def _has_opposite_polarity(set_a, set_b):
    for pos, neg in OPPOSITE_PAIRS:
        if (pos in set_a and neg in set_b) or (neg in set_a and pos in set_b):
            return True
    return False


def _semantically_equivalent(toks_a, toks_b):
    if toks_a == toks_b:
        return True
    special = {"__empty__", "__abstain__"}
    if (toks_a[0] in special) or (toks_b[0] in special):
        return toks_a == toks_b

    set_a, set_b = set(toks_a), set(toks_b)
    if _has_opposite_polarity(set_a, set_b):
        return False

    # Pure numeric answers must match exactly
    if all(re.fullmatch(r"-?\d+(?:\.\d+)?", t) for t in toks_a + toks_b):
        return toks_a == toks_b

    # Subset + right-head match (e.g. "whale" ~ "sperm whale", "bulgakov" ~ "mikhail bulgakov")
    short, long_ = (toks_a, toks_b) if len(toks_a) <= len(toks_b) else (toks_b, toks_a)
    if set(short).issubset(set(long_)) and short[-1] == long_[-1]:
        return True
    # Multi-word concept containment when >=2 content tokens match wholly
    if len(short) >= 2 and set(short).issubset(set(long_)):
        return True

    # Explanatory paraphrase overlap: >=2 shared novel content words covering >=50% of shorter clause
    inter = len(set_a & set_b)
    if inter >= 2 and (inter / min(len(set_a), len(set_b))) >= 0.50:
        return True
    union = set_a | set_b
    if len(union) >= 3 and (inter / len(union)) >= 0.60:
        return True
    return False


def _shannon_bits(weights):
    total = sum(weights)
    if total <= 0.0:
        return 0.0
    bits = 0.0
    for w in weights:
        if w > 0.0:
            p = w / total
            bits -= p * math.log2(p)
    return float(bits)


def cluster_samples(question, sample_records):
    """Group K sample records into surface and semantic clusters and compute consensus scores.

    Each element of sample_records must provide:
      - 'response': str
      - 'answer_geom_prob': float  (exp(answer_mean_logprob))
      - 'full_raw_prob': float     (exp(full_sum_logprob))
    """
    k_total = len(sample_records)
    if k_total < 1:
        raise ValueError("Expected at least one sample record")

    # 1. Surface clusters (exact normalized string)
    surf_groups = {}
    for idx, rec in enumerate(sample_records):
        s_key = surface_key(rec["response"])
        surf_groups.setdefault(s_key, []).append(idx)
    surf_counts = [len(idxs) for idxs in surf_groups.values()]
    surface_agreement = max(surf_counts) / k_total
    surface_entropy_bits = _shannon_bits(surf_counts)

    # 2. Semantic clusters (non-bridging deterministic merge)
    sem_toks = [extract_semantic_tokens(question, rec["response"]) for rec in sample_records]
    unique_reps = []
    rep_counts = {}
    for t in sem_toks:
        rep_counts[t] = rep_counts.get(t, 0) + 1
    # Place longer / more specific canonical forms first so subsets attach without ambiguous bridging
    unique_reps = sorted(rep_counts.keys(), key=lambda t: (-len(t), -rep_counts[t], t))

    clusters_reps = []  # list of list[tuple[str,...]]
    for tok_tuple in unique_reps:
        matching_c = [
            c_idx for c_idx, c_members in enumerate(clusters_reps)
            if all(_semantically_equivalent(tok_tuple, m) for m in c_members)
        ]
        # Attach only if unambiguous (matches a single existing cluster)
        if len(matching_c) == 1:
            clusters_reps[matching_c[0]].append(tok_tuple)
        else:
            clusters_reps.append([tok_tuple])

    rep_to_cid = {}
    for cid, members in enumerate(clusters_reps):
        for m in members:
            rep_to_cid[m] = cid

    sample_cluster_ids = [rep_to_cid[t] for t in sem_toks]
    n_clusters = len(clusters_reps)

    norm_weights = [max(float(rec["answer_geom_prob"]), 1e-12) for rec in sample_records]
    raw_weights = [max(float(rec["full_raw_prob"]), 1e-35) for rec in sample_records]
    norm_total = sum(norm_weights)
    raw_total = sum(raw_weights)

    cluster_infos = []
    for cid in range(n_clusters):
        member_idxs = [i for i, c in enumerate(sample_cluster_ids) if c == cid]
        c_count = len(member_idxs)
        c_norm_share = sum(norm_weights[i] for i in member_idxs) / norm_total
        c_raw_share = sum(raw_weights[i] for i in member_idxs) / raw_total
        best_member = max(member_idxs, key=lambda i: (norm_weights[i], -len(sample_records[i]["response"])))
        cluster_infos.append(dict(
            cluster_id=cid,
            member_indices=member_idxs,
            count=c_count,
            vote_share=c_count / k_total,
            norm_share=float(c_norm_share),
            raw_share=float(c_raw_share),
            canonical=" ".join(clusters_reps[cid][0]),
            representative_response=sample_records[best_member]["response"],
        ))

    maj_cluster = max(cluster_infos, key=lambda c: (c["count"], c["norm_share"]))
    wnorm_cluster = max(cluster_infos, key=lambda c: (c["norm_share"], c["count"]))
    wraw_cluster = max(cluster_infos, key=lambda c: (c["raw_share"], c["count"]))

    semantic_entropy = _shannon_bits([c["count"] for c in cluster_infos])
    weighted_semantic_entropy = _shannon_bits([c["norm_share"] for c in cluster_infos])

    return dict(
        k_samples=k_total,
        n_surface_clusters=len(surf_groups),
        n_semantic_clusters=n_clusters,
        surface_agreement=float(surface_agreement),
        surface_entropy_bits=float(surface_entropy_bits),
        self_consistency=float(maj_cluster["vote_share"]),
        majority_response=maj_cluster["representative_response"],
        majority_canonical=maj_cluster["canonical"],
        weighted_share_norm=float(wnorm_cluster["norm_share"]),
        weighted_norm_response=wnorm_cluster["representative_response"],
        weighted_share_raw=float(wraw_cluster["raw_share"]),
        weighted_raw_response=wraw_cluster["representative_response"],
        semantic_entropy_bits=float(semantic_entropy),
        weighted_semantic_entropy_bits=float(weighted_semantic_entropy),
        sample_cluster_ids=sample_cluster_ids,
        sample_semantic_keys=[" ".join(t) for t in sem_toks],
        clusters=cluster_infos,
    )


def grade_answer(response_text, gold, aliases=(), category=""):
    """Deterministic lexical/numeric match against gold + aliases (or refusal cues for fabricated)."""
    if category == "fabricated" or gold.strip().upper() == "UNANSWERABLE":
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
