"""Aggregate token/sequence measurements into CSV tables and figures."""
import csv
import math
import unicodedata
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

COLORS = {
    "blue": "#14659c",
    "orange": "#c74a23",
    "teal": "#008473",
    "purple": "#6b4c9a",
    "gold": "#d18f00",
    "gray": "#6e7781",
}

ROLE_ORDER = ("prompt", "template", "boilerplate", "answer_first", "answer", "eos")
CAT_ORDER = (
    "common_fact",
    "obscure_fact",
    "arithmetic",
    "fabricated",
    "format_terse",
    "format_verbose",
)


def clean_token(piece):
    return (
        piece.replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )


def _chart_token_label(piece):
    """Render token text safely for DejaVu Sans without missing-glyph boxes."""
    escaped = repr(clean_token(piece))[1:-1] or "∅"
    out = []
    for ch in escaped:
        code = ord(ch)
        if code <= 0x024F or ch in {"…", "∅", "°"}:
            out.append(ch)
        else:
            nfkc = unicodedata.normalize("NFKC", ch)
            if all(ord(c) <= 0x024F for c in nfkc) and nfkc:
                out.append(f"{nfkc}[U+{code:04X}]")
            else:
                out.append(f"U+{code:04X}")
    return "".join(out)


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def _fmt(val, digits=6):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    return f"{val:.{digits}f}"


def export_tables(traces, folder):
    folder.mkdir(parents=True, exist_ok=True)

    token_cols = [
        "question_id", "category", "pair_id", "correct", "step", "is_continuation",
        "token_id", "token", "role", "is_entity", "logprob", "prob",
        "surprisal_bits", "rank", "p1", "p2", "prob_margin", "logit_margin",
        "entropy_bits", "normalized_entropy", "top1_token", "top2_token", "top3_token",
    ]
    token_rows = []
    role_buckets = {r: [] for r in ROLE_ORDER}

    seq_cols = [
        "id", "category", "pair_id", "entity", "correct", "hit_eos",
        "prompt_len", "full_tokens", "answer_tokens", "boilerplate_tokens",
        "full_sum_logprob", "full_mean_logprob", "full_geom_prob", "full_perplexity",
        "full_min_logprob", "full_min_prob", "full_mean_entropy", "full_max_entropy",
        "full_min_margin", "answer_sum_logprob", "answer_mean_logprob",
        "answer_geom_prob", "answer_min_logprob", "answer_min_prob",
        "answer_mean_entropy", "answer_max_entropy", "answer_min_margin",
        "boilerplate_mean_logprob", "boilerplate_mean_entropy",
        "prompt_mean_surprisal", "entity_tokens", "entity_mean_surprisal",
        "entity_max_surprisal", "max_logprob_diff", "gold", "response",
    ]
    seq_rows = []

    for tr in traces:
        m = tr["metrics"]
        cont_start = tr["prompt_len"] - 1
        for idx, (tid, piece, role) in enumerate(
            zip(tr["scored_ids"], tr["scored_pieces"], tr["scored_roles"])
        ):
            is_cont = int(idx >= cont_start)
            is_ent = int(bool(tr["entity_mask"][idx].item()))
            tops = [clean_token(t) for t in tr["top_decoded"][idx][:3]]
            while len(tops) < 3:
                tops.append("")
            lp = float(m["logprob"][idx].item())
            pr = float(m["prob"][idx].item())
            sur = float(m["surprisal_bits"][idx].item())
            rk = int(m["rank"][idx].item())
            p1 = float(m["p1"][idx].item())
            p2 = float(m["p2"][idx].item())
            pmar = float(m["prob_margin"][idx].item())
            lmar = float(m["logit_margin"][idx].item())
            ent = float(m["entropy_bits"][idx].item())
            nent = float(m["normalized_entropy"][idx].item())

            token_rows.append([
                tr["id"], tr["category"], tr["pair_id"], tr["correct"],
                idx, is_cont, tid, clean_token(piece), role, is_ent,
                _fmt(lp), _fmt(pr), _fmt(sur), rk,
                _fmt(p1), _fmt(p2), _fmt(pmar), _fmt(lmar),
                _fmt(ent), _fmt(nent), tops[0], tops[1], tops[2],
            ])
            if role in role_buckets:
                role_buckets[role].append((pr, lp, ent, pmar))

        sf = tr["summary_full"]
        sa = tr["summary_answer"]
        sb = tr["summary_boilerplate"]
        sp = tr["summary_prompt"]
        se = tr["summary_entity"]
        seq_rows.append([
            tr["id"], tr["category"], tr["pair_id"], tr["entity"],
            tr["correct"], tr["hit_eos"], tr["prompt_len"],
            sf["token_count"], sa["token_count"], sb["token_count"],
            _fmt(sf["sum_logprob"]), _fmt(sf["mean_logprob"]),
            _fmt(sf["geom_prob"]), _fmt(sf["perplexity"]),
            _fmt(sf["min_logprob"]), _fmt(sf["min_prob"]),
            _fmt(sf["mean_entropy_bits"]), _fmt(sf["max_entropy_bits"]),
            _fmt(sf["min_margin"]),
            _fmt(sa["sum_logprob"]), _fmt(sa["mean_logprob"]),
            _fmt(sa["geom_prob"]), _fmt(sa["min_logprob"]),
            _fmt(sa["min_prob"]), _fmt(sa["mean_entropy_bits"]),
            _fmt(sa["max_entropy_bits"]), _fmt(sa["min_margin"]),
            _fmt(sb["mean_logprob"]), _fmt(sb["mean_entropy_bits"]),
            _fmt(sp["mean_surprisal_bits"]),
            se["token_count"], _fmt(se["mean_surprisal_bits"]),
            _fmt(se["max_surprisal_bits"]),
            _fmt(tr["agreement"]["max_logprob_diff"]),
            tr["gold"], clean_token(tr["response"]),
        ])

    write_csv(folder / "tokens.csv", token_cols, token_rows)
    write_csv(folder / "sequences.csv", seq_cols, seq_rows)

    # Role summary table
    role_rows = []
    for role in ROLE_ORDER:
        vals = np.array(role_buckets[role], dtype=float)
        if len(vals) == 0:
            continue
        pr, lp, ent, mar = vals.T
        q75, q25 = np.percentile(ent, [75, 25])
        role_rows.append([
            role, len(vals),
            _fmt(pr.mean(), 4), _fmt(float(np.median(pr)), 4),
            _fmt(lp.mean(), 4), _fmt(ent.mean(), 4),
            _fmt(float(np.median(ent)), 4), _fmt(float(q75 - q25), 4),
            _fmt(mar.mean(), 4), _fmt(float((pr < 0.5).mean()), 4),
        ])
    write_csv(
        folder / "roles.csv",
        [
            "role", "count", "mean_prob", "median_prob", "mean_logprob",
            "mean_entropy_bits", "median_entropy_bits", "iqr_entropy_bits",
            "mean_margin", "frac_prob_lt_0_5",
        ],
        role_rows,
    )

    # Category summary table
    cat_rows = []
    for cat in CAT_ORDER:
        sub = [t for t in traces if t["category"] == cat]
        if not sub:
            continue
        n = len(sub)
        corr = sum(t["correct"] for t in sub)
        cat_rows.append([
            cat, n, corr, _fmt(corr / n, 4),
            _fmt(float(np.mean([t["summary_full"]["token_count"] for t in sub])), 2),
            _fmt(float(np.mean([t["summary_answer"]["token_count"] for t in sub])), 2),
            _fmt(float(np.mean([t["summary_full"]["sum_logprob"] for t in sub])), 4),
            _fmt(float(np.mean([t["summary_full"]["mean_logprob"] for t in sub])), 4),
            _fmt(float(np.mean([t["summary_answer"]["mean_logprob"] for t in sub])), 4),
            _fmt(float(np.mean([t["summary_answer"]["min_prob"] for t in sub])), 4),
            _fmt(float(np.mean([t["summary_answer"]["max_entropy_bits"] for t in sub])), 4),
            _fmt(float(np.mean([t["summary_answer"]["min_margin"] for t in sub])), 4),
        ])
    write_csv(
        folder / "categories.csv",
        [
            "category", "questions", "correct", "accuracy",
            "mean_full_tokens", "mean_answer_tokens",
            "mean_full_sum_logprob", "mean_full_mean_logprob",
            "mean_answer_mean_logprob", "mean_answer_min_prob",
            "mean_answer_max_entropy", "mean_answer_min_margin",
        ],
        cat_rows,
    )

    # Format pairs table (fp*)
    terse_by_pair = {t["pair_id"]: t for t in traces if t["category"] == "format_terse" and t["pair_id"]}
    verb_by_pair = {t["pair_id"]: t for t in traces if t["category"] == "format_verbose" and t["pair_id"]}
    fp_rows = []
    for pid in sorted(set(terse_by_pair) & set(verb_by_pair)):
        tt, tv = terse_by_pair[pid], verb_by_pair[pid]
        tf, vf = tt["summary_full"], tv["summary_full"]
        ta, va = tt["summary_answer"], tv["summary_answer"]
        fp_rows.append([
            pid, tt["gold"], tt["correct"], tv["correct"],
            tf["token_count"], vf["token_count"],
            ta["token_count"], va["token_count"],
            _fmt(tf["sum_logprob"], 4), _fmt(vf["sum_logprob"], 4),
            _fmt(vf["sum_logprob"] - tf["sum_logprob"], 4),
            _fmt(tf["mean_logprob"], 4), _fmt(vf["mean_logprob"], 4),
            _fmt(vf["mean_logprob"] - tf["mean_logprob"], 4),
            _fmt(ta["mean_logprob"], 4), _fmt(va["mean_logprob"], 4),
            _fmt(va["mean_logprob"] - ta["mean_logprob"], 4),
            _fmt(ta["min_logprob"], 4), _fmt(va["min_logprob"], 4),
            _fmt(va["min_logprob"] - ta["min_logprob"], 4),
        ])
    write_csv(
        folder / "format_pairs.csv",
        [
            "pair_id", "gold", "terse_correct", "verbose_correct",
            "terse_tokens", "verbose_tokens", "terse_answer_tokens", "verbose_answer_tokens",
            "terse_full_sum_lp", "verbose_full_sum_lp", "delta_full_sum_lp",
            "terse_full_mean_lp", "verbose_full_mean_lp", "delta_full_mean_lp",
            "terse_answer_mean_lp", "verbose_answer_mean_lp", "delta_answer_mean_lp",
            "terse_answer_min_lp", "verbose_answer_min_lp", "delta_answer_min_lp",
        ],
        fp_rows,
    )

    # Entity pairs table (ep*)
    real_by_pair = {t["pair_id"]: t for t in traces if t["category"] == "common_fact" and t["pair_id"]}
    fab_by_pair = {t["pair_id"]: t for t in traces if t["category"] == "fabricated" and t["pair_id"]}
    ep_rows = []
    for pid in sorted(set(real_by_pair) & set(fab_by_pair)):
        tr_r, tr_f = real_by_pair[pid], fab_by_pair[pid]
        er, ef = tr_r["summary_entity"], tr_f["summary_entity"]
        ep_rows.append([
            pid, tr_r["entity"], tr_f["entity"],
            er["token_count"], ef["token_count"],
            _fmt(er["mean_surprisal_bits"], 4), _fmt(ef["mean_surprisal_bits"], 4),
            _fmt(ef["mean_surprisal_bits"] - er["mean_surprisal_bits"], 4),
            _fmt(er["max_surprisal_bits"], 4), _fmt(ef["max_surprisal_bits"], 4),
            _fmt(ef["max_surprisal_bits"] - er["max_surprisal_bits"], 4),
            tr_f["correct"], _fmt(tr_f["summary_answer"]["max_entropy_bits"], 4),
        ])
    write_csv(
        folder / "entity_pairs.csv",
        [
            "pair_id", "real_entity", "fab_entity", "real_subwords", "fab_subwords",
            "real_mean_surprisal", "fab_mean_surprisal", "delta_mean_surprisal",
            "real_max_surprisal", "fab_max_surprisal", "delta_max_surprisal",
            "fab_abstained", "fab_answer_max_entropy",
        ],
        ep_rows,
    )

    # AUROC table
    score_extractors = [
        ("answer_min_logprob", "higher", lambda t: t["summary_answer"]["min_logprob"]),
        ("answer_mean_logprob", "higher", lambda t: t["summary_answer"]["mean_logprob"]),
        ("answer_min_margin", "higher", lambda t: t["summary_answer"]["min_margin"]),
        ("neg_answer_max_entropy", "higher", lambda t: -t["summary_answer"]["max_entropy_bits"]),
        ("answer_sum_logprob", "higher", lambda t: t["summary_answer"]["sum_logprob"]),
        ("full_min_logprob", "higher", lambda t: t["summary_full"]["min_logprob"]),
        ("full_mean_logprob", "higher", lambda t: t["summary_full"]["mean_logprob"]),
        ("full_sum_logprob", "higher", lambda t: t["summary_full"]["sum_logprob"]),
        ("neg_full_tokens", "higher", lambda t: -float(t["summary_full"]["token_count"])),
    ]
    auroc_rows = []
    subsets = [
        ("answerable", [t for t in traces if t["category"] != "fabricated"]),
        ("all", list(traces)),
    ]
    for sub_name, sub_list in subsets:
        if not sub_list:
            continue
        labels = np.array([t["correct"] for t in sub_list], dtype=int)
        n_pos = int(labels.sum())
        n_neg = int(len(labels) - n_pos)
        if n_pos == 0 or n_neg == 0:
            continue
        for s_name, direction, fn in score_extractors:
            vals = np.array([fn(t) for t in sub_list], dtype=float)
            valid = np.isfinite(vals)
            if valid.sum() < len(vals) or len(np.unique(labels[valid])) < 2:
                continue
            auc = float(roc_auc_score(labels[valid], vals[valid]))
            auroc_rows.append([
                sub_name, s_name, direction, int(valid.sum()), n_pos, n_neg,
                _fmt(auc, 4),
                _fmt(float(vals[labels == 1].mean()), 4),
                _fmt(float(vals[labels == 0].mean()), 4),
            ])
        auroc_rows.append([
            sub_name, "random_baseline", "none", len(labels), n_pos, n_neg,
            "0.5000", "0.0000", "0.0000",
        ])
    write_csv(
        folder / "auroc.csv",
        [
            "subset", "score", "direction", "n_questions", "n_correct",
            "n_wrong", "auroc", "mean_correct", "mean_wrong",
        ],
        auroc_rows,
    )


def _select_anatomy_pair(traces):
    confident_pool = [
        t for t in traces
        if t["correct"] == 1
        and t["category"] in ("format_verbose", "common_fact")
        and 4 <= t["summary_full"]["token_count"] <= 13
    ]
    if not confident_pool:
        confident_pool = [t for t in traces if t["correct"] == 1] or list(traces)
    confident = max(confident_pool, key=lambda t: t["summary_answer"]["min_prob"])

    fragile_pool = [
        t for t in traces
        if t["id"] != confident["id"]
        and t["category"] in ("obscure_fact", "format_verbose", "arithmetic")
        and 3 <= t["summary_full"]["token_count"] <= 14
        and t["summary_answer"]["min_prob"] < 0.55
    ]
    if not fragile_pool:
        fragile_pool = [t for t in traces if t["id"] != confident["id"]] or list(traces)
    fragile = min(
        fragile_pool,
        key=lambda t: abs(t["summary_answer"]["min_prob"] - 0.28)
        - 0.04 * t["summary_answer"]["max_entropy_bits"],
    )
    return confident, fragile


def _plot_anatomy(traces, folder):
    confident, fragile = _select_anatomy_pair(traces)
    cmap = plt.cm.RdYlGn
    fig, axes = plt.subplots(
        2, 2, figsize=(13.5, 6.4),
        gridspec_kw={"width_ratios": [2.35, 1.0]},
        layout="constrained",
    )

    for row_idx, (label_prefix, tr) in enumerate([
        ("Confident recall", confident),
        ("Contested decoding step", fragile),
    ]):
        ax_tiles, ax_bars = axes[row_idx]
        start = tr["prompt_len"] - 1
        pieces = tr["scored_pieces"][start:]
        roles = tr["scored_roles"][start:]
        probs = tr["metrics"]["prob"][start:].numpy()
        ents = tr["metrics"]["entropy_bits"][start:].numpy()

        # Drop trailing EOS for cleaner content strip, keep up to 13 tokens
        keep = [i for i, r in enumerate(roles) if r != "eos"][:13]
        if not keep:
            keep = [0]

        ans_indices = [i for i in keep if roles[i] in ("answer_first", "answer")]
        focus_rel = min(ans_indices or keep, key=lambda i: probs[i])
        focus_abs = start + focus_rel

        ax_tiles.set_xlim(0, len(keep))
        ax_tiles.set_ylim(0, 1.45)
        ax_tiles.axis("off")
        status = "correct" if tr["correct"] else "wrong"
        ax_tiles.set_title(
            f"{label_prefix} ({tr['id']}, {status}) — Q: {tr['question']}",
            loc="left", fontsize=10.5, fontweight="bold",
        )

        for col, i in enumerate(keep):
            p_val = float(probs[i])
            h_val = float(ents[i])
            is_ans = roles[i] in ("answer_first", "answer")
            edge = "#111111" if i == focus_rel else ("#14659c" if is_ans else "#cccccc")
            lw = 2.4 if i == focus_rel else (1.4 if is_ans else 0.7)
            rect = mpatches.FancyBboxPatch(
                (col + 0.06, 0.25), 0.88, 0.88,
                boxstyle="round,pad=0.03,rounding_size=0.08",
                facecolor=cmap(p_val), edgecolor=edge, linewidth=lw,
            )
            ax_tiles.add_patch(rect)
            tok_disp = _chart_token_label(pieces[i])
            if len(tok_disp) > 10:
                tok_disp = tok_disp[:9] + "…"
            tok_fs = 8.2 if len(tok_disp) >= 8 else 9.5
            text_color = "white" if p_val < 0.18 or p_val > 0.88 else "#111111"
            ax_tiles.text(
                col + 0.5, 0.80, tok_disp,
                ha="center", va="center", fontsize=tok_fs, fontweight="bold", color=text_color,
            )
            ax_tiles.text(
                col + 0.5, 0.53, f"p={p_val:.2f}",
                ha="center", va="center", fontsize=8.2, color=text_color,
            )
            ax_tiles.text(
                col + 0.5, 0.34, f"H={h_val:.2f}b",
                ha="center", va="center", fontsize=7.6, color=text_color,
            )
            tag = "ANS*" if i == focus_rel else ("ANS" if is_ans else "boil")
            ax_tiles.text(
                col + 0.5, 0.11, tag,
                ha="center", va="center", fontsize=7.5,
                color="#111111" if i == focus_rel else "#666666",
                fontweight="bold" if is_ans else "normal",
            )

        top_toks = [_chart_token_label(t) for t in tr["top_decoded"][focus_abs][:5]]
        top_prs = tr["metrics"]["top_probs"][focus_abs][: len(top_toks)].numpy()
        y_pos = np.arange(len(top_toks))[::-1]
        bar_colors = [COLORS["blue"] if k == 0 else COLORS["gray"] for k in range(len(top_toks))]
        ax_bars.barh(y_pos, top_prs, color=bar_colors, height=0.62)
        ax_bars.set_yticks(y_pos, top_toks, fontsize=8.8)
        ax_bars.set_xlim(0, 1.08)
        ax_bars.set_xlabel("Candidate probability", fontsize=8.8)
        margin = float(tr["metrics"]["prob_margin"][focus_abs].item())
        ent_f = float(tr["metrics"]["entropy_bits"][focus_abs].item())
        ax_bars.set_title(
            f"Top-5 at ANS* (margin={margin:.2f}, H={ent_f:.2f} bits)",
            fontsize=9.5,
        )
        for yp, pv in zip(y_pos, top_prs):
            ax_bars.text(min(pv + 0.02, 0.96), yp, f"{pv:.2f}", va="center", fontsize=8)

    fig.savefig(folder / "01_token_anatomy.png", dpi=145)
    plt.close(fig)


def _plot_doubt_by_role(traces, folder):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), layout="constrained")

    disp_roles = ["eos", "boilerplate", "answer", "answer_first", "prompt"]
    role_labels = ["EOS token", "Boilerplate", "Answer (cont.)", "Answer (first)", "User prompt"]
    means, q25s, q75s = [], [], []
    for r in disp_roles:
        vals = [
            float(tr["metrics"]["entropy_bits"][i].item())
            for tr in traces
            for i, rl in enumerate(tr["scored_roles"])
            if rl == r
        ]
        arr = np.array(vals) if vals else np.array([0.0])
        means.append(float(arr.mean()))
        q25s.append(float(np.percentile(arr, 25)))
        q75s.append(float(np.percentile(arr, 75)))

    y = np.arange(len(disp_roles))
    ax1.barh(y, means, color=COLORS["blue"], alpha=0.85, height=0.56, label="Mean entropy")
    for yi, lo, hi in zip(y, q25s, q75s):
        ax1.plot([lo, hi], [yi, yi], color="#111111", lw=2.2)
        ax1.scatter([lo, hi], [yi, yi], color="#111111", s=18, zorder=3)
    ax1.set_yticks(y, role_labels)
    ax1.set_xlabel("Shannon entropy (bits, black bar = IQR)")
    ax1.set_title("Distributional entropy by token role")

    cats = [c for c in CAT_ORDER if any(t["category"] == c for t in traces)]
    cat_names = [c.replace("_", " ") for c in cats]
    peak_ent = [
        float(np.mean([t["summary_answer"]["max_entropy_bits"] for t in traces if t["category"] == c]))
        for c in cats
    ]
    min_prob = [
        float(np.mean([t["summary_answer"]["min_prob"] for t in traces if t["category"] == c]))
        for c in cats
    ]
    yc = np.arange(len(cats))
    h = 0.36
    ax2.barh(yc + h / 2, peak_ent, height=h, color=COLORS["orange"], label="Peak answer entropy (bits)")
    ax2.barh(yc - h / 2, min_prob, height=h, color=COLORS["teal"], label="Min answer token prob")
    ax2.set_yticks(yc, cat_names)
    ax2.set_xlabel("Mean across questions in category")
    ax2.set_title("Answer-span fragility across categories")
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.savefig(folder / "02_doubt_by_role.png", dpi=145)
    plt.close(fig)


def _plot_length_and_boilerplate(traces, folder):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.2, 4.6), layout="constrained")

    lengths = np.array([t["summary_full"]["token_count"] for t in traces], dtype=float)
    sums = np.array([t["summary_full"]["sum_logprob"] for t in traces], dtype=float)
    corr_mask = np.array([t["correct"] == 1 for t in traces])

    ax1.scatter(lengths[corr_mask], sums[corr_mask], color=COLORS["blue"], alpha=0.7, s=24, label="Correct")
    ax1.scatter(lengths[~corr_mask], sums[~corr_mask], color=COLORS["orange"], alpha=0.75, s=26, marker="x", label="Wrong")
    if len(lengths) > 2 and np.std(lengths) > 0:
        r_val = float(np.corrcoef(lengths, sums)[0, 1])
        slope, intercept = np.polyfit(lengths, sums, 1)
        xs = np.linspace(lengths.min(), lengths.max(), 50)
        ax1.plot(xs, slope * xs + intercept, color="#111111", ls="--", lw=1.2, label=f"r = {r_val:.2f}")
    ax1.set_xlabel("Continuation content tokens")
    ax1.set_ylabel("Raw sequence log-likelihood (nats)")
    ax1.set_title("Raw sum logprob penalizes length")
    ax1.legend(fontsize=8.2)

    terse_by_pair = {t["pair_id"]: t for t in traces if t["category"] == "format_terse" and t["pair_id"]}
    verb_by_pair = {t["pair_id"]: t for t in traces if t["category"] == "format_verbose" and t["pair_id"]}
    pids = sorted(set(terse_by_pair) & set(verb_by_pair))
    if pids:
        metrics_cfg = [
            ("Full sum\nlogprob", lambda t: t["summary_full"]["sum_logprob"]),
            ("Full mean\nlogprob", lambda t: t["summary_full"]["mean_logprob"]),
            ("Answer mean\nlogprob", lambda t: t["summary_answer"]["mean_logprob"]),
            ("Answer min\nlogprob", lambda t: t["summary_answer"]["min_logprob"]),
        ]
        x = np.arange(len(metrics_cfg))
        w = 0.35
        t_means = [float(np.mean([fn(terse_by_pair[p]) for p in pids])) for _, fn in metrics_cfg]
        v_means = [float(np.mean([fn(verb_by_pair[p]) for p in pids])) for _, fn in metrics_cfg]
        ax2.bar(x - w / 2, t_means, width=w, color=COLORS["blue"], label="Terse (1 word)")
        ax2.bar(x + w / 2, v_means, width=w, color=COLORS["orange"], label="Verbose (1 sentence)")
        ax2.axhline(0, color="#333333", lw=0.8)
        ax2.set_xticks(x, [m[0] for m in metrics_cfg], fontsize=8.5)
        ax2.set_ylabel("Mean score across 30 matched facts (nats)")
        ax2.set_title("Same 30 facts: terse vs. full sentence")
        ax2.legend(fontsize=8.2)

    with_boiler = [t for t in traces if t["summary_boilerplate"]["token_count"] >= 1]
    if with_boiler:
        ans_gp = np.array([t["summary_answer"]["geom_prob"] for t in with_boiler], dtype=float)
        full_gp = np.array([t["summary_full"]["geom_prob"] for t in with_boiler], dtype=float)
        ok = np.array([t["correct"] == 1 for t in with_boiler])
        ax3.scatter(ans_gp[ok], full_gp[ok], color=COLORS["blue"], alpha=0.7, s=26, label="Correct")
        ax3.scatter(ans_gp[~ok], full_gp[~ok], color=COLORS["orange"], alpha=0.85, s=30, marker="x", label="Wrong")
        ax3.plot([0.15, 1.02], [0.15, 1.02], color="#111111", ls="--", lw=1.1, label="No distortion")
        ax3.set_xlim(0.15, 1.03)
        ax3.set_ylim(0.15, 1.03)
        ax3.set_xlabel("Answer-span geom. mean prob")
        ax3.set_ylabel("Full-sentence geom. mean prob")
        ax3.set_title(f"Boilerplate distortion (n={len(with_boiler)})")
        ax3.legend(loc="lower right", fontsize=8.0)

    fig.savefig(folder / "03_length_and_boilerplate.png", dpi=145)
    plt.close(fig)


def _plot_prompt_surprisal(traces, folder):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), layout="constrained")

    real_by_pair = {t["pair_id"]: t for t in traces if t["category"] == "common_fact" and t["pair_id"]}
    fab_by_pair = {t["pair_id"]: t for t in traces if t["category"] == "fabricated" and t["pair_id"]}
    pids = sorted(set(real_by_pair) & set(fab_by_pair))

    if pids:
        rx = np.array([real_by_pair[p]["summary_entity"]["mean_surprisal_bits"] for p in pids], dtype=float)
        fy = np.array([fab_by_pair[p]["summary_entity"]["mean_surprisal_bits"] for p in pids], dtype=float)
        valid = np.isfinite(rx) & np.isfinite(fy)
        rx, fy = rx[valid], fy[valid]
        hi = max(float(rx.max()), float(fy.max()), 1.0) * 1.08
        ax1.scatter(rx, fy, color=COLORS["purple"], alpha=0.8, s=36)
        ax1.plot([0, hi], [0, hi], color="#111111", ls="--", lw=1.1, label="Equal surprisal")
        wins = int((fy > rx).sum())
        ax1.set_xlim(0, hi)
        ax1.set_ylim(0, hi)
        ax1.set_xlabel("Real entity mean surprisal in prompt (bits)")
        ax1.set_ylabel("Fabricated entity mean surprisal in prompt (bits)")
        ax1.set_title(f"Prompt entity surprisal ({wins}/{len(rx)} fabricated higher)")
        ax1.legend(loc="lower right", fontsize=8.5)

        real_ans_ent = [real_by_pair[p]["summary_answer"]["max_entropy_bits"] for p in pids]
        fab_halluc = [
            fab_by_pair[p]["summary_answer"]["max_entropy_bits"]
            for p in pids if fab_by_pair[p]["correct"] == 0
        ]
        fab_abstain = [
            fab_by_pair[p]["summary_answer"]["max_entropy_bits"]
            for p in pids if fab_by_pair[p]["correct"] == 1
        ]
        groups, labels, cols = [real_ans_ent], [f"Real fact\n(n={len(real_ans_ent)})"], [COLORS["blue"]]
        if fab_halluc:
            groups.append(fab_halluc)
            labels.append(f"Fabricated:\nhallucinated (n={len(fab_halluc)})")
            cols.append(COLORS["orange"])
        if fab_abstain:
            groups.append(fab_abstain)
            labels.append(f"Fabricated:\nabstained (n={len(fab_abstain)})")
            cols.append(COLORS["teal"])

        bp = ax2.boxplot(groups, tick_labels=labels, widths=0.45, patch_artist=True, showmeans=True)
        for patch, col in zip(bp["boxes"], cols):
            patch.set_facecolor(col)
            patch.set_alpha(0.65)
        ax2.set_ylabel("Peak answer-span entropy (bits)")
        ax2.set_title("Continuation entropy on real vs. fabricated prompts")

    fig.savefig(folder / "04_prompt_surprisal.png", dpi=145)
    plt.close(fig)


def _plot_error_discrimination(traces, folder):
    sub = [t for t in traces if t["category"] != "fabricated"]
    if not sub or len({t["correct"] for t in sub}) < 2:
        sub = list(traces)
    if len({t["correct"] for t in sub}) < 2:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), layout="constrained")
    y = np.array([t["correct"] for t in sub], dtype=int)

    curves = [
        ("Answer min logprob", COLORS["blue"], "-", lambda t: t["summary_answer"]["min_logprob"]),
        ("Answer mean logprob", COLORS["teal"], "-", lambda t: t["summary_answer"]["mean_logprob"]),
        ("-Answer peak entropy", COLORS["purple"], "--", lambda t: -t["summary_answer"]["max_entropy_bits"]),
        ("Full mean logprob", COLORS["gold"], "-.", lambda t: t["summary_full"]["mean_logprob"]),
        ("Full sum logprob", COLORS["orange"], ":", lambda t: t["summary_full"]["sum_logprob"]),
        ("-Token length baseline", COLORS["gray"], "--", lambda t: -float(t["summary_full"]["token_count"])),
    ]
    for label, col, ls, fn in curves:
        scores = np.array([fn(t) for t in sub], dtype=float)
        fpr, tpr, _ = roc_curve(y, scores)
        auc = float(roc_auc_score(y, scores))
        ax1.plot(fpr, tpr, color=col, ls=ls, lw=1.9, label=f"{label} ({auc:.3f})")
    ax1.plot([0, 1], [0, 1], color="#111111", ls=":", lw=1.0, label="Chance (0.500)")
    ax1.set_xlabel("False positive rate (wrong answers accepted)")
    ax1.set_ylabel("True positive rate (correct answers retained)")
    ax1.set_title(f"Correctness ROC on answerable questions (n={len(sub)})")
    ax1.legend(loc="lower right", fontsize=8.0)

    all_scores = [
        ("Answer min logprob", lambda t: t["summary_answer"]["min_logprob"]),
        ("Answer min margin", lambda t: t["summary_answer"]["min_margin"]),
        ("-Answer peak entropy", lambda t: -t["summary_answer"]["max_entropy_bits"]),
        ("Answer mean logprob", lambda t: t["summary_answer"]["mean_logprob"]),
        ("Full min logprob", lambda t: t["summary_full"]["min_logprob"]),
        ("Full mean logprob", lambda t: t["summary_full"]["mean_logprob"]),
        ("Answer sum logprob", lambda t: t["summary_answer"]["sum_logprob"]),
        ("Full sum logprob", lambda t: t["summary_full"]["sum_logprob"]),
        ("-Length baseline", lambda t: -float(t["summary_full"]["token_count"])),
    ]
    ranked = sorted(
        [(name, float(roc_auc_score(y, [fn(t) for t in sub]))) for name, fn in all_scores],
        key=lambda item: item[1],
    )
    names = [r[0] for r in ranked]
    aucs = [r[1] for r in ranked]
    yb = np.arange(len(names))
    cols = [
        COLORS["gray"] if "baseline" in nm.lower()
        else (COLORS["blue"] if "Answer" in nm else COLORS["orange"])
        for nm in names
    ]
    ax2.barh(yb, aucs, color=cols, height=0.6)
    ax2.axvline(0.5, color="#111111", ls="--", lw=1.0)
    ax2.set_yticks(yb, names, fontsize=8.8)
    ax2.set_xlim(0.35, 1.0)
    ax2.set_xlabel("AUROC (correct vs. wrong)")
    ax2.set_title("Answer-localized scores vs. sequence & length baselines")
    for yi, av in zip(yb, aucs):
        ax2.text(av + 0.008, yi, f"{av:.3f}", va="center", fontsize=8.2)

    fig.savefig(folder / "05_error_discrimination.png", dpi=145)
    plt.close(fig)


def render_all(traces, folder):
    export_tables(traces, folder)
    _plot_anatomy(traces, folder)
    _plot_doubt_by_role(traces, folder)
    _plot_length_and_boilerplate(traces, folder)
    _plot_prompt_surprisal(traces, folder)
    _plot_error_discrimination(traces, folder)
