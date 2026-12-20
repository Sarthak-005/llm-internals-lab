"""Export multi-answer confidence CSV tables and render five experiment figures."""
import csv
import math
import unicodedata

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from .clustering import cluster_samples, grade_answer

COLORS = {
    "blue": "#14659c",
    "orange": "#c74a23",
    "teal": "#008473",
    "purple": "#6b4c9a",
    "gold": "#d18f00",
    "gray": "#6e7781",
}

CAT_ORDER = (
    "common_fact",
    "obscure_fact",
    "arithmetic",
    "fabricated",
    "format_verbose",
    "open_phrasing",
)


def clean_text(text):
    return (
        str(text)
        .replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )


def _safe_label(text, max_len=26):
    out = []
    for ch in str(text):
        code = ord(ch)
        if code <= 0x024F or ch in {"…", "°"}:
            out.append(ch)
        else:
            nfkc = unicodedata.normalize("NFKC", ch)
            out.append(nfkc if nfkc and all(ord(c) <= 0x024F for c in nfkc) else f"U+{code:04X}")
    s = "".join(out).strip()
    return (s[: max_len - 1] + "…") if len(s) > max_len else (s or "∅")


def _fmt(val, digits=4):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    return f"{val:.{digits}f}"


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def _compute_scaling_rows(traces):
    if not traces:
        return []
    k_max = min(len(t["samples"]) for t in traces)
    ks = sorted({k for k in (1, 2, 3, 4, 5, 6, 8, 10, k_max) if 1 <= k <= k_max})
    subsets = [
        ("answerable", [t for t in traces if t["category"] != "fabricated"]),
        ("all", list(traces)),
    ]
    rows = []
    for sub_name, sub_traces in subsets:
        if not sub_traces:
            continue
        for k in ks:
            maj_ok, wnorm_ok = [], []
            sc_scores, wn_scores, nse_scores, n_clusts = [], [], [], []
            for t in sub_traces:
                sub_s = t["samples"][:k]
                c = cluster_samples(t["question"], sub_s)
                aliases = [a.strip() for a in t.get("aliases", "").split("|") if a.strip()]
                m_ok = int(bool(grade_answer(c["majority_response"], t["gold"], aliases, t["category"])))
                w_ok = int(bool(grade_answer(c["weighted_norm_response"], t["gold"], aliases, t["category"])))
                maj_ok.append(m_ok)
                wnorm_ok.append(w_ok)
                sc_scores.append(c["self_consistency"])
                wn_scores.append(c["weighted_share_norm"])
                nse_scores.append(-c["semantic_entropy_bits"])
                n_clusts.append(c["n_semantic_clusters"])

            y_maj = np.array(maj_ok, dtype=int)
            y_wn = np.array(wnorm_ok, dtype=int)
            auc_sc = float(roc_auc_score(y_maj, sc_scores)) if len(np.unique(y_maj)) == 2 else float("nan")
            auc_wn = float(roc_auc_score(y_wn, wn_scores)) if len(np.unique(y_wn)) == 2 else float("nan")
            auc_nse = float(roc_auc_score(y_maj, nse_scores)) if len(np.unique(y_maj)) == 2 else float("nan")
            rows.append([
                sub_name, k,
                _fmt(float(y_maj.mean()), 4),
                _fmt(float(y_wn.mean()), 4),
                _fmt(auc_sc, 4),
                _fmt(auc_wn, 4),
                _fmt(auc_nse, 4),
                _fmt(float(np.mean(n_clusts)), 3),
            ])
    return rows


def _compute_temp_rows(temp_sweep):
    rows = []
    for temp in sorted(temp_sweep.keys()):
        t_list = temp_sweep[temp]
        if not t_list:
            continue
        ans_list = [t for t in t_list if t["category"] != "fabricated"]
        ans_acc = float(np.mean([t["majority_correct"] for t in ans_list])) if ans_list else float("nan")
        all_acc = float(np.mean([t["majority_correct"] for t in t_list]))

        def _safe_auc(sub):
            y = np.array([x["majority_correct"] for x in sub], dtype=int)
            s = np.array([x["clustered"]["weighted_share_norm"] for x in sub], dtype=float)
            return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")

        rows.append([
            f"{temp:.2f}",
            len(t_list),
            len(ans_list),
            _fmt(ans_acc, 4),
            _fmt(all_acc, 4),
            _fmt(float(np.mean([t["clustered"]["n_surface_clusters"] for t in t_list])), 3),
            _fmt(float(np.mean([t["clustered"]["n_semantic_clusters"] for t in t_list])), 3),
            _fmt(float(np.mean([t["clustered"]["self_consistency"] for t in t_list])), 4),
            _fmt(float(np.mean([t["clustered"]["semantic_entropy_bits"] for t in t_list])), 4),
            _fmt(_safe_auc(ans_list), 4),
            _fmt(_safe_auc(t_list), 4),
        ])
    return rows


def export_tables(traces, folder, temp_sweep=None):
    folder.mkdir(parents=True, exist_ok=True)

    # 1. samples.csv
    sample_cols = [
        "question_id", "category", "sample_idx", "cluster_id", "semantic_key",
        "correct", "full_tokens", "answer_tokens", "full_sum_logprob",
        "full_mean_logprob", "full_raw_prob", "answer_mean_logprob",
        "answer_geom_prob", "answer_min_prob", "answer_max_entropy", "response",
    ]
    sample_rows = []
    for t in traces:
        cids = t["clustered"]["sample_cluster_ids"]
        skeys = t["clustered"]["sample_semantic_keys"]
        for s, cid, skey in zip(t["samples"], cids, skeys):
            sample_rows.append([
                t["id"], t["category"], s["sample_idx"], cid, clean_text(skey),
                s["correct"], s["full_tokens"], s["answer_tokens"],
                _fmt(s["full_sum_logprob"], 5), _fmt(s["full_mean_logprob"], 5),
                _fmt(s["full_raw_prob"], 6), _fmt(s["answer_mean_logprob"], 5),
                _fmt(s["answer_geom_prob"], 5), _fmt(s["answer_min_prob"], 5),
                _fmt(s["answer_max_entropy"], 5), clean_text(s["response"]),
            ])
    write_csv(folder / "samples.csv", sample_cols, sample_rows)

    # 2. questions_summary.csv
    q_cols = [
        "id", "category", "pair_id", "greedy_correct", "majority_correct",
        "weighted_norm_correct", "weighted_raw_correct", "sample_accuracy",
        "greedy_tokens", "greedy_answer_min_logprob", "greedy_answer_min_prob",
        "greedy_answer_max_entropy", "mean_sample_token_entropy",
        "mean_sample_peak_entropy", "n_surface_clusters", "n_semantic_clusters",
        "surface_agreement", "self_consistency", "weighted_share_norm",
        "weighted_share_raw", "greedy_cluster_share", "greedy_weighted_share",
        "semantic_entropy_bits", "weighted_semantic_entropy_bits",
        "verbalized_conf", "verbalized_token_prob", "verbalized_raw",
        "gold", "greedy_response", "majority_response",
    ]
    q_rows = []
    for t in traces:
        g = t["greedy"]
        c = t["clustered"]
        v = t["verbal"]
        q_rows.append([
            t["id"], t["category"], t["pair_id"],
            t["greedy_correct"], t["majority_correct"],
            t["weighted_norm_correct"], t["weighted_raw_correct"],
            _fmt(t["sample_accuracy"], 4), g["full_tokens"],
            _fmt(g["answer_min_logprob"], 5), _fmt(g["answer_min_prob"], 5),
            _fmt(g["answer_max_entropy"], 5),
            _fmt(t["mean_sample_token_entropy"], 5),
            _fmt(t["mean_sample_peak_entropy"], 5),
            c["n_surface_clusters"], c["n_semantic_clusters"],
            _fmt(c["surface_agreement"], 4), _fmt(c["self_consistency"], 4),
            _fmt(c["weighted_share_norm"], 4), _fmt(c["weighted_share_raw"], 4),
            _fmt(t["greedy_cluster_share"], 4), _fmt(t["greedy_weighted_share"], 4),
            _fmt(c["semantic_entropy_bits"], 4),
            _fmt(c["weighted_semantic_entropy_bits"], 4),
            _fmt(v["verbalized_conf"], 4), _fmt(v["verbalized_token_prob"], 4),
            clean_text(v["raw_text"]),
            t["gold"], clean_text(g["response"]), clean_text(c["majority_response"]),
        ])
    write_csv(folder / "questions_summary.csv", q_cols, q_rows)

    # 3. categories.csv
    cat_cols = [
        "category", "questions", "greedy_correct", "greedy_accuracy",
        "majority_correct", "majority_accuracy", "weighted_norm_accuracy",
        "weighted_raw_accuracy", "mean_surface_clusters", "mean_semantic_clusters",
        "mean_surface_agreement", "mean_self_consistency",
        "mean_weighted_share_norm", "mean_greedy_peak_entropy",
        "mean_semantic_entropy_bits", "mean_verbalized_conf",
    ]
    cat_rows = []
    for cat in CAT_ORDER:
        sub = [t for t in traces if t["category"] == cat]
        if not sub:
            continue
        n = len(sub)
        g_ok = sum(t["greedy_correct"] for t in sub)
        m_ok = sum(t["majority_correct"] for t in sub)
        wn_ok = sum(t["weighted_norm_correct"] for t in sub)
        wr_ok = sum(t["weighted_raw_correct"] for t in sub)
        cat_rows.append([
            cat, n, g_ok, _fmt(g_ok / n, 4),
            m_ok, _fmt(m_ok / n, 4),
            _fmt(wn_ok / n, 4), _fmt(wr_ok / n, 4),
            _fmt(float(np.mean([t["clustered"]["n_surface_clusters"] for t in sub])), 2),
            _fmt(float(np.mean([t["clustered"]["n_semantic_clusters"] for t in sub])), 2),
            _fmt(float(np.mean([t["clustered"]["surface_agreement"] for t in sub])), 4),
            _fmt(float(np.mean([t["clustered"]["self_consistency"] for t in sub])), 4),
            _fmt(float(np.mean([t["clustered"]["weighted_share_norm"] for t in sub])), 4),
            _fmt(float(np.mean([t["greedy"]["answer_max_entropy"] for t in sub])), 4),
            _fmt(float(np.mean([t["clustered"]["semantic_entropy_bits"] for t in sub])), 4),
            _fmt(float(np.mean([t["verbal"]["verbalized_conf"] for t in sub])), 4),
        ])
    write_csv(folder / "categories.csv", cat_cols, cat_rows)

    # 4. scaling_k.csv
    write_csv(
        folder / "scaling_k.csv",
        [
            "subset", "k", "majority_accuracy", "weighted_norm_accuracy",
            "auroc_self_consistency", "auroc_weighted_norm",
            "auroc_neg_semantic_entropy", "mean_semantic_clusters",
        ],
        _compute_scaling_rows(traces),
    )

    # 5. temp_sweep.csv
    if temp_sweep:
        write_csv(
            folder / "temp_sweep.csv",
            [
                "temperature", "n_questions", "n_answerable",
                "answerable_majority_acc", "all_majority_acc",
                "mean_surface_clusters", "mean_semantic_clusters",
                "mean_self_consistency", "mean_semantic_entropy_bits",
                "auroc_answerable_weighted_norm", "auroc_all_weighted_norm",
            ],
            _compute_temp_rows(temp_sweep),
        )

    # 6. auroc.csv (both greedy_correct target and majority_correct target)
    greedy_estimators = [
        ("greedy_weighted_share", lambda t: t["greedy_weighted_share"]),
        ("greedy_cluster_share", lambda t: t["greedy_cluster_share"]),
        ("weighted_share_norm", lambda t: t["clustered"]["weighted_share_norm"]),
        ("self_consistency", lambda t: t["clustered"]["self_consistency"]),
        ("neg_semantic_entropy", lambda t: -t["clustered"]["semantic_entropy_bits"]),
        ("neg_weighted_sem_entropy", lambda t: -t["clustered"]["weighted_semantic_entropy_bits"]),
        ("weighted_share_raw", lambda t: t["clustered"]["weighted_share_raw"]),
        ("surface_agreement", lambda t: t["clustered"]["surface_agreement"]),
        ("greedy_answer_min_logprob", lambda t: t["greedy"]["answer_min_logprob"]),
        ("neg_greedy_answer_max_entropy", lambda t: -t["greedy"]["answer_max_entropy"]),
        ("greedy_full_mean_logprob", lambda t: t["greedy"]["full_mean_logprob"]),
        ("verbalized_conf", lambda t: t["verbal"]["verbalized_conf"]),
        ("neg_greedy_tokens", lambda t: -float(t["greedy"]["full_tokens"])),
    ]
    majority_estimators = [
        ("weighted_share_norm", lambda t: t["clustered"]["weighted_share_norm"]),
        ("self_consistency", lambda t: t["clustered"]["self_consistency"]),
        ("neg_weighted_sem_entropy", lambda t: -t["clustered"]["weighted_semantic_entropy_bits"]),
        ("neg_semantic_entropy", lambda t: -t["clustered"]["semantic_entropy_bits"]),
        ("weighted_share_raw", lambda t: t["clustered"]["weighted_share_raw"]),
        ("surface_agreement", lambda t: t["clustered"]["surface_agreement"]),
        ("greedy_answer_min_logprob", lambda t: t["greedy"]["answer_min_logprob"]),
        ("verbalized_conf", lambda t: t["verbal"]["verbalized_conf"]),
    ]

    auroc_rows = []
    subsets = [
        ("answerable", [t for t in traces if t["category"] != "fabricated"]),
        ("all", list(traces)),
    ]
    for sub_name, sub_list in subsets:
        if not sub_list:
            continue
        for target_name, label_key, est_list in [
            ("greedy_correct", "greedy_correct", greedy_estimators),
            ("majority_correct", "majority_correct", majority_estimators),
        ]:
            y = np.array([t[label_key] for t in sub_list], dtype=int)
            n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
            if n_pos == 0 or n_neg == 0:
                continue
            for s_name, fn in est_list:
                vals = np.array([fn(t) for t in sub_list], dtype=float)
                valid = np.isfinite(vals)
                if valid.sum() < 2 or len(np.unique(y[valid])) < 2:
                    continue
                yv, sv = y[valid], vals[valid]
                auc = float(roc_auc_score(yv, sv))
                auroc_rows.append([
                    sub_name, target_name, s_name, int(valid.sum()),
                    int(yv.sum()), int(len(yv) - yv.sum()),
                    _fmt(auc, 4),
                    _fmt(float(sv[yv == 1].mean()), 4),
                    _fmt(float(sv[yv == 0].mean()), 4),
                ])
            auroc_rows.append([
                sub_name, target_name, "random_baseline", len(y),
                n_pos, n_neg, "0.5000", "0.0000", "0.0000",
            ])
    write_csv(
        folder / "auroc.csv",
        [
            "subset", "target", "score", "n_questions",
            "n_correct", "n_wrong", "auroc", "mean_correct", "mean_wrong",
        ],
        auroc_rows,
    )


def _plot_lexical_vs_epistemic(traces, folder):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.2),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
        layout="constrained",
    )

    groups = [
        ("Common & verbose facts", ("common_fact", "format_verbose"), COLORS["blue"], "o"),
        ("Open phrasing (sentences)", ("open_phrasing",), COLORS["teal"], "s"),
        ("Obscure & arithmetic", ("obscure_fact", "arithmetic"), COLORS["gold"], "^"),
        ("Fabricated entities", ("fabricated",), COLORS["orange"], "X"),
    ]
    for label, cats, col, marker in groups:
        sub = [t for t in traces if t["category"] in cats]
        if not sub:
            continue
        xs = [t["greedy"]["answer_max_entropy"] for t in sub]
        ys = [t["clustered"]["semantic_entropy_bits"] for t in sub]
        ax1.scatter(xs, ys, color=col, marker=marker, alpha=0.78, s=34, label=f"{label} (n={len(sub)})")

    ax1.axvline(1.2, color="#333333", ls="--", lw=1.0, alpha=0.7)
    ax1.axhline(0.75, color="#333333", ls="--", lw=1.0, alpha=0.7)
    ax1.set_xlabel("Single-pass greedy peak answer token entropy (bits)")
    ax1.set_ylabel("Multi-sample semantic cluster entropy (bits)")
    ax1.set_title("Separating wording doubt from factual guesswork")
    ax1.legend(loc="upper left", fontsize=8.2)

    # Pick one lexical-variation example (high token entropy, 1 semantic cluster) and one epistemic split
    lex_pool = [
        t for t in traces
        if t["majority_correct"] == 1
        and t["clustered"]["n_semantic_clusters"] == 1
        and t["clustered"]["n_surface_clusters"] >= 3
    ] or list(traces)
    lex_ex = max(lex_pool, key=lambda t: t["greedy"]["answer_max_entropy"] + 0.3 * t["clustered"]["n_surface_clusters"])

    epi_pool = [
        t for t in traces
        if t["clustered"]["n_semantic_clusters"] >= 4
    ] or list(traces)
    epi_ex = max(epi_pool, key=lambda t: t["clustered"]["semantic_entropy_bits"])

    for ex, offset in ((lex_ex, (0.12, -0.18)), (epi_ex, (-0.55, 0.15))):
        gx = ex["greedy"]["answer_max_entropy"]
        gy = ex["clustered"]["semantic_entropy_bits"]
        ax1.annotate(
            ex["id"],
            xy=(gx, gy),
            xytext=(max(gx + offset[0], 0.05), max(gy + offset[1], 0.05)),
            fontsize=8.5,
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", lw=0.9, color="#222222"),
        )

    # Right panel: compare surface vs semantic cluster counts on the two highlighted questions
    cats_bar = [
        f"{lex_ex['id']} ({lex_ex['category'].replace('_', ' ')})\nLexical variation",
        f"{epi_ex['id']} ({epi_ex['category'].replace('_', ' ')})\nEpistemic split",
    ]
    surf_n = [lex_ex["clustered"]["n_surface_clusters"], epi_ex["clustered"]["n_surface_clusters"]]
    sem_n = [lex_ex["clustered"]["n_semantic_clusters"], epi_ex["clustered"]["n_semantic_clusters"]]
    xb = np.arange(2)
    w = 0.32
    ax2.bar(xb - w / 2, surf_n, width=w, color=COLORS["gray"], label="Distinct surface strings")
    ax2.bar(xb + w / 2, sem_n, width=w, color=COLORS["teal"], label="Distinct semantic clusters")
    ax2.set_xticks(xb, cats_bar, fontsize=9)
    ax2.set_ylabel(f"Clusters across K={lex_ex['clustered']['k_samples']} samples")
    ax2.set_ylim(0, max(max(surf_n), max(sem_n)) + 2.2)
    ax2.set_title("Surface phrasing vs. clustered meaning")
    ax2.legend(loc="upper left", fontsize=8.5)
    for i, (sn, mn) in enumerate(zip(surf_n, sem_n)):
        ax2.text(i - w / 2, sn + 0.2, str(sn), ha="center", fontsize=9, fontweight="bold")
        ax2.text(i + w / 2, mn + 0.2, str(mn), ha="center", fontsize=9, fontweight="bold")

    fig.savefig(folder / "01_lexical_vs_epistemic.png", dpi=145)
    plt.close(fig)


def _plot_clustering_and_voting(traces, folder):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9), layout="constrained")
    cats = [c for c in CAT_ORDER if any(t["category"] == c for t in traces)]
    labels = [c.replace("_", "\n") for c in cats]
    x = np.arange(len(cats))
    w = 0.26

    surf = [float(np.mean([t["clustered"]["surface_agreement"] for t in traces if t["category"] == c])) for c in cats]
    sem = [float(np.mean([t["clustered"]["self_consistency"] for t in traces if t["category"] == c])) for c in cats]
    wnorm = [float(np.mean([t["clustered"]["weighted_share_norm"] for t in traces if t["category"] == c])) for c in cats]

    ax1.bar(x - w, surf, width=w, color=COLORS["gray"], label="Surface string match")
    ax1.bar(x, sem, width=w, color=COLORS["blue"], label="Semantic self-consistency")
    ax1.bar(x + w, wnorm, width=w, color=COLORS["teal"], label="Prob-weighted share (norm)")
    ax1.set_xticks(x, labels, fontsize=8.5)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("Mean agreement across K samples")
    ax1.set_title("Naive string matching fractures on sentences")
    ax1.legend(loc="lower left", fontsize=8.2)

    g_acc = [float(np.mean([t["greedy_correct"] for t in traces if t["category"] == c])) for c in cats]
    m_acc = [float(np.mean([t["majority_correct"] for t in traces if t["category"] == c])) for c in cats]
    wn_acc = [float(np.mean([t["weighted_norm_correct"] for t in traces if t["category"] == c])) for c in cats]
    wr_acc = [float(np.mean([t["weighted_raw_correct"] for t in traces if t["category"] == c])) for c in cats]

    w2 = 0.20
    ax2.bar(x - 1.5 * w2, g_acc, width=w2, color=COLORS["gray"], label="Greedy (K=1)")
    ax2.bar(x - 0.5 * w2, m_acc, width=w2, color=COLORS["blue"], label="Majority vote")
    ax2.bar(x + 0.5 * w2, wn_acc, width=w2, color=COLORS["teal"], label="Weighted (norm)")
    ax2.bar(x + 1.5 * w2, wr_acc, width=w2, color=COLORS["orange"], label="Weighted (raw sum)")
    ax2.set_xticks(x, labels, fontsize=8.5)
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("Empirical accuracy")
    ax2.set_title("Greedy vs. multi-sample voting accuracy")
    ax2.legend(loc="lower left", fontsize=8.0)

    fig.savefig(folder / "02_clustering_and_voting.png", dpi=145)
    plt.close(fig)


def _plot_budget_and_temperature(traces, folder, temp_sweep=None):
    has_temp = bool(temp_sweep) and len(temp_sweep) >= 2
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), layout="constrained")
    ax1, ax2 = axes

    scaling_rows = _compute_scaling_rows(traces)
    ans_rows = [r for r in scaling_rows if r[0] == "answerable"]
    if ans_rows:
        ks = [int(r[1]) for r in ans_rows]
        m_acc = [float(r[2]) for r in ans_rows]
        auc_wn = [float(r[5]) if r[5] else float("nan") for r in ans_rows]
        auc_sc = [float(r[4]) if r[4] else float("nan") for r in ans_rows]

        ax1.plot(ks, m_acc, marker="o", lw=2.0, color=COLORS["teal"], label="Majority-vote accuracy")
        if all(np.isfinite(auc_wn)):
            ax1.plot(ks, auc_wn, marker="s", lw=2.0, color=COLORS["blue"], label="AUROC: Weighted semantic share")
        if all(np.isfinite(auc_sc)):
            ax1.plot(ks, auc_sc, marker="^", lw=1.8, ls="--", color=COLORS["purple"], label="AUROC: Unweighted self-consistency")
        ax1.set_xlabel("Number of sampled completions (k)")
        ax1.set_ylabel("Score on answerable questions")
        ax1.set_xticks(ks)
        ax1.set_title("Convergence with sample budget k")
        ax1.legend(loc="lower right", fontsize=8.2)

    if has_temp:
        t_rows = _compute_temp_rows(temp_sweep)
        temps = [f"T={r[0]}" for r in t_rows]
        sem_c = [float(r[6]) for r in t_rows]
        surf_c = [float(r[5]) for r in t_rows]
        acc_a = [float(r[3]) if r[3] else 0.0 for r in t_rows]
        auc_all = [float(r[10]) if r[10] else 0.0 for r in t_rows]

        xt = np.arange(len(temps))
        wt = 0.30
        ax2_r = ax2.twinx()
        ax2.bar(xt - wt / 2, surf_c, width=wt, color=COLORS["gray"], alpha=0.7, label="Mean surface clusters")
        ax2.bar(xt + wt / 2, sem_c, width=wt, color=COLORS["orange"], alpha=0.75, label="Mean semantic clusters")
        ax2_r.plot(xt, acc_a, marker="o", lw=2.1, color=COLORS["teal"], label="Answerable accuracy")
        sc_t = [float(r[7]) for r in t_rows]
        if all(r[10] for r in t_rows):
            auc_all = [float(r[10]) for r in t_rows]
            ax2_r.plot(xt, auc_all, marker="s", lw=2.1, color=COLORS["blue"], label="All-prompt AUROC")
        else:
            ax2_r.plot(xt, sc_t, marker="s", lw=2.1, color=COLORS["blue"], label="Mean self-consistency")
        ax2.set_xticks(xt, temps)
        ax2.set_ylabel("Mean cluster count across K samples")
        ax2_r.set_ylabel("Accuracy / Self-consistency")
        ax2_r.set_ylim(0.4, 1.15)
        ax2.set_title(f"Temperature sensitivity (n={t_rows[0][1]} stratified slice)")
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8)
    else:
        all_rows = [r for r in scaling_rows if r[0] == "all"]
        if all_rows:
            ks = [int(r[1]) for r in all_rows]
            cl = [float(r[7]) for r in all_rows]
            ax2.plot(ks, cl, marker="o", lw=2.0, color=COLORS["orange"])
            ax2.set_xlabel("Number of sampled completions (k)")
            ax2.set_ylabel("Mean semantic clusters discovered")
            ax2.set_title("Semantic diversity discovered vs. k")

    fig.savefig(folder / "03_budget_and_temperature.png", dpi=145)
    plt.close(fig)


def _plot_verbalized_confidence(traces, folder):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7), layout="constrained")

    v_ok = [t["verbal"]["verbalized_conf"] * 100.0 for t in traces if t["greedy_correct"] == 1]
    v_err = [t["verbal"]["verbalized_conf"] * 100.0 for t in traces if t["greedy_correct"] == 0]
    bins = np.linspace(0, 100, 12)
    ax1.hist(
        [v_ok, v_err],
        bins=bins,
        label=[f"Greedy correct (n={len(v_ok)})", f"Greedy wrong (n={len(v_err)})"],
        color=[COLORS["blue"], COLORS["orange"]],
        alpha=0.82,
    )
    ax1.set_xlabel("Verbalized self-confidence (%)")
    ax1.set_ylabel("Number of questions")
    ax1.set_title("Stated confidence clusters near 90–100%")
    ax1.legend(loc="upper left", fontsize=8.5)

    ok_mask = np.array([t["greedy_correct"] == 1 for t in traces])
    sc_vals = np.array([t["greedy_cluster_share"] for t in traces], dtype=float)
    vb_vals = np.array([t["verbal"]["verbalized_conf"] for t in traces], dtype=float)
    rng = np.random.default_rng(42)
    jx = np.clip(sc_vals + rng.uniform(-0.015, 0.015, size=len(sc_vals)), 0.0, 1.02)
    jy = np.clip(vb_vals + rng.uniform(-0.012, 0.012, size=len(vb_vals)), 0.0, 1.02)

    ax2.scatter(jx[ok_mask], jy[ok_mask], color=COLORS["blue"], alpha=0.7, s=28, label="Greedy correct")
    ax2.scatter(jx[~ok_mask], jy[~ok_mask], color=COLORS["orange"], alpha=0.85, s=34, marker="x", label="Greedy wrong")
    ax2.plot([0, 1], [0, 1], color="#222222", ls="--", lw=1.0, label="Verbal = Behavioral")
    ax2.set_xlim(-0.04, 1.05)
    ax2.set_ylim(-0.04, 1.05)
    ax2.set_xlabel("Behavioral agreement with greedy answer (K samples)")
    ax2.set_ylabel("Verbalized self-confidence (0–1)")
    ax2.set_title("Verbalized claims vs. multi-sample consensus")
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.savefig(folder / "04_verbalized_confidence.png", dpi=145)
    plt.close(fig)


def _plot_auroc_shootout(traces, folder):
    ans_sub = [t for t in traces if t["category"] != "fabricated"]
    if len({t["greedy_correct"] for t in traces}) < 2:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0), layout="constrained")
    roc_sub = traces
    y = np.array([t["greedy_correct"] for t in roc_sub], dtype=int)

    curves = [
        ("Greedy-meaning weighted share", COLORS["blue"], "-", lambda t: t["greedy_weighted_share"]),
        ("-Semantic entropy (K samples)", COLORS["teal"], "-", lambda t: -t["clustered"]["semantic_entropy_bits"]),
        ("Lab 02: Greedy answer min logprob", COLORS["purple"], "--", lambda t: t["greedy"]["answer_min_logprob"]),
        ("Naive surface string agreement", COLORS["gold"], "-.", lambda t: t["clustered"]["surface_agreement"]),
        ("Verbalized self-confidence", COLORS["orange"], ":", lambda t: t["verbal"]["verbalized_conf"]),
    ]
    for label, col, ls, fn in curves:
        s = np.array([fn(t) for t in roc_sub], dtype=float)
        fpr, tpr, _ = roc_curve(y, s)
        auc = float(roc_auc_score(y, s))
        ax1.plot(fpr, tpr, color=col, ls=ls, lw=2.0, label=f"{label} ({auc:.3f})")
    ax1.plot([0, 1], [0, 1], color="#111111", ls=":", lw=1.0, label="Chance (0.500)")
    ax1.set_xlabel("False positive rate (wrong greedy answers accepted)")
    ax1.set_ylabel("True positive rate (correct greedy answers retained)")
    ax1.set_title(f"Error-detection ROC across all prompts (n={len(roc_sub)})")
    ax1.legend(loc="lower right", fontsize=8.0)

    bar_metrics = [
        ("Greedy-meaning weighted share", lambda t: t["greedy_weighted_share"]),
        ("Greedy-meaning vote share", lambda t: t["greedy_cluster_share"]),
        ("-Weighted semantic entropy", lambda t: -t["clustered"]["weighted_semantic_entropy_bits"]),
        ("-Semantic entropy", lambda t: -t["clustered"]["semantic_entropy_bits"]),
        ("Modal weighted share (norm)", lambda t: t["clustered"]["weighted_share_norm"]),
        ("Lab 02: Answer min logprob", lambda t: t["greedy"]["answer_min_logprob"]),
        ("Lab 02: -Answer peak entropy", lambda t: -t["greedy"]["answer_max_entropy"]),
        ("Modal weighted share (raw)", lambda t: t["clustered"]["weighted_share_raw"]),
        ("Surface string agreement", lambda t: t["clustered"]["surface_agreement"]),
        ("Verbalized confidence", lambda t: t["verbal"]["verbalized_conf"]),
    ]

    y_all = np.array([t["greedy_correct"] for t in traces], dtype=int)
    y_ans = np.array([t["greedy_correct"] for t in ans_sub], dtype=int) if ans_sub else y_all
    has_ans = len(np.unique(y_ans)) == 2

    rows = []
    for name, fn in bar_metrics:
        auc_all = float(roc_auc_score(y_all, [fn(t) for t in traces]))
        auc_ans = float(roc_auc_score(y_ans, [fn(t) for t in ans_sub])) if has_ans else auc_all
        rows.append((name, auc_all, auc_ans))
    rows.sort(key=lambda r: r[1])

    yb = np.arange(len(rows))
    h = 0.36
    ax2.barh(yb + h / 2, [r[1] for r in rows], height=h, color=COLORS["blue"], label=f"All prompts (n={len(traces)})")
    if has_ans:
        ax2.barh(yb - h / 2, [r[2] for r in rows], height=h, color=COLORS["teal"], alpha=0.82, label=f"Answerable (n={len(ans_sub)})")
    ax2.axvline(0.5, color="#111111", ls="--", lw=1.0)
    ax2.set_yticks(yb, [r[0] for r in rows], fontsize=8.5)
    ax2.set_xlim(0.40, 1.03)
    ax2.set_xlabel("AUROC predicting greedy correctness")
    ax2.set_title("Multi-sample semantic vs. single-pass & verbalized")
    ax2.legend(loc="lower right", fontsize=8.2)
    for yi, (_, a_all, _) in enumerate(rows):
        ax2.text(a_all + 0.006, yi + h / 2, f"{a_all:.3f}", va="center", fontsize=7.8)

    fig.savefig(folder / "05_auroc_shootout.png", dpi=145)
    plt.close(fig)


def render_all(traces, folder, temp_sweep=None):
    export_tables(traces, folder, temp_sweep=temp_sweep)
    _plot_lexical_vs_epistemic(traces, folder)
    _plot_clustering_and_voting(traces, folder)
    _plot_budget_and_temperature(traces, folder, temp_sweep=temp_sweep)
    _plot_verbalized_confidence(traces, folder)
    _plot_auroc_shootout(traces, folder)
