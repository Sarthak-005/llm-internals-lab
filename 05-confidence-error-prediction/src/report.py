"""Export CSV summaries and render the 5 selective error-prediction figures for Lab 05."""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from .models import (
    evaluate_combiners_over_splits,
    evaluate_layerwise_probes,
    make_loto_splits,
    make_stratified_splits,
    oof_platt_risk,
)
from .selective import (
    budget_operating_point,
    discrimination_curves,
    oracle_risk_coverage,
    risk_coverage_curve,
    selective_summary,
)

TIER_ORDER = (
    "tier1_easy",
    "tier2_medium",
    "tier3_hard_fact",
    "tier4_hard_math",
    "tier5_trap",
)

COLORS = {
    "navy": "#14365d",
    "blue": "#1f6feb",
    "teal": "#0d9488",
    "orange": "#d95f02",
    "crimson": "#c1121f",
    "purple": "#7b2cbf",
    "gold": "#c98a00",
    "gray": "#6e7781",
}


def write_csv(path, columns, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def _fmt(val, digits=4):
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return ""
    return f"{float(val):.{digits}f}"


def _safe_sub_auroc(scores, labels):
    if len(labels) < 2 or len(np.unique(labels)) < 2 or np.std(scores) < 1e-12:
        return 0.5
    return float(roc_auc_score(labels, scores))


def evaluate_all_selective(records, prompt_cube, answer_cube, seed=42):
    """Run layerwise probes, single-signal metrics, 5-fold OOF combiners, and LOTO generalization."""
    y_err = np.array([int(r["error"]) for r in records], dtype=int)
    n = len(y_err)
    n_pos = int(y_err.sum())
    n_neg = n - n_pos
    n_splits = max(2, min(5, min(n_pos, n_neg))) if min(n_pos, n_neg) >= 2 else 2

    prompt_layers = evaluate_layerwise_probes(prompt_cube, y_err, n_splits=n_splits, seed=seed)
    answer_layers = evaluate_layerwise_probes(answer_cube, y_err, n_splits=n_splits, seed=seed)
    shuffled_layers = evaluate_layerwise_probes(
        answer_cube, y_err, n_splits=n_splits, seed=seed, shuffle_labels=True
    )

    splits_oof = make_stratified_splits(y_err, n_splits=n_splits, seed=seed)
    comb_oof = evaluate_combiners_over_splits(records, prompt_cube, answer_cube, y_err, splits_oof, seed=seed)

    raw_min_risk = np.array([1.0 - r["token_min_prob"] for r in records], dtype=np.float64)
    raw_geom_risk = np.array([1.0 - r["token_geom_prob"] for r in records], dtype=np.float64)
    platt_min_oof = oof_platt_risk(raw_min_risk, y_err, splits_oof)
    platt_geom_oof = oof_platt_risk(raw_geom_risk, y_err, splits_oof)

    rng = np.random.default_rng(202605)
    random_scores = rng.uniform(0.0, 1.0, size=n)

    last_d = prompt_cube.shape[1] - 1
    oof_signals = {
        "random_control": ("control", "0", random_scores),
        "shuffled_probe_L28": ("control", "1x_pass", shuffled_layers[last_d]),
        "depth0_prompt_probe": ("control", "0_tok_prefill", prompt_layers[0]),
        "depth0_answer_probe": ("control", "1x_pass", answer_layers[0]),
        "answer_length_baseline": ("control", "1x_pass", np.array([float(r["answer_tokens"]) for r in records])),
        "prompt_mean_surprisal": ("single_lab02", "0_tok_prefill", np.array([r["prompt_mean_surprisal"] for r in records])),
        "prompt_last_entropy": ("single_lab02", "0_tok_prefill", np.array([r["prompt_last_entropy"] for r in records])),
        "probe_prompt_L28": ("single_lab01", "0_tok_prefill", prompt_layers[last_d]),
        "probe_prompt_late": ("single_lab01", "0_tok_prefill", comb_oof["probe_prompt_late"]),
        "probe_answer_L28": ("single_lab01", "1x_pass", answer_layers[last_d]),
        "probe_answer_late": ("single_lab01", "1x_pass", comb_oof["probe_answer_late"]),
        "seq_raw_risk": ("single_lab02", "1x_pass", np.array([1.0 - r["seq_raw_prob"] for r in records])),
        "token_geom_risk": ("single_lab02", "1x_pass", raw_geom_risk),
        "token_min_risk": ("single_lab02", "1x_pass", raw_min_risk),
        "answer_min_margin_risk": ("single_lab02", "1x_pass", np.array([1.0 - r["answer_min_margin"] for r in records])),
        "answer_max_entropy": ("single_lab02", "1x_pass", np.array([r["answer_max_entropy"] for r in records])),
        "platt_geom_risk": ("single_lab04", "1x_pass", platt_geom_oof),
        "platt_min_risk": ("single_lab04", "1x_pass", platt_min_oof),
        "verbalized_doubt": ("single_lab03", "2x_pass", np.array([1.0 - r["verbalized_conf"] for r in records])),
        "sample_vote_disagree": ("single_lab03", "5x_samples", np.array([1.0 - r["sample_consistency"] for r in records])),
        "sample_weighted_disagree": ("single_lab03", "5x_samples", np.array([1.0 - r["sample_weighted"] for r in records])),
        "semantic_entropy": ("single_lab03", "5x_samples", np.array([r["semantic_entropy"] for r in records])),
        "combiner_pregen": ("combiner_tierA", "0_tok_prefill", comb_oof["combiner_pregen"]),
        "combiner_whitebox_1pass": ("combiner_tierB", "1x_pass", comb_oof["combiner_whitebox_1pass"]),
        "combiner_blackbox_multi": ("combiner_tierC", "5x_samples", comb_oof["combiner_blackbox_multi"]),
        "combiner_full_all": ("combiner_tierD", "6x_total", comb_oof["combiner_full_all"]),
    }

    # Leave-One-Tier-Out (LOTO) evaluation
    splits_loto = make_loto_splits(records)
    loto_signals = {}
    if len(splits_loto) >= 2:
        comb_loto = evaluate_combiners_over_splits(records, prompt_cube, answer_cube, y_err, splits_loto, seed=seed)
        platt_min_loto = oof_platt_risk(raw_min_risk, y_err, splits_loto)
        loto_signals = {
            "probe_prompt_late": ("single_lab01", "0_tok_prefill", comb_loto["probe_prompt_late"]),
            "probe_answer_late": ("single_lab01", "1x_pass", comb_loto["probe_answer_late"]),
            "token_min_risk": ("single_lab02", "1x_pass", raw_min_risk),
            "answer_min_margin_risk": ("single_lab02", "1x_pass", np.array([1.0 - r["answer_min_margin"] for r in records])),
            "platt_min_risk": ("single_lab04", "1x_pass", platt_min_loto),
            "sample_weighted_disagree": ("single_lab03", "5x_samples", np.array([1.0 - r["sample_weighted"] for r in records])),
            "combiner_pregen": ("combiner_tierA", "0_tok_prefill", comb_loto["combiner_pregen"]),
            "combiner_whitebox_1pass": ("combiner_tierB", "1x_pass", comb_loto["combiner_whitebox_1pass"]),
            "combiner_blackbox_multi": ("combiner_tierC", "5x_samples", comb_loto["combiner_blackbox_multi"]),
            "combiner_full_all": ("combiner_tierD", "6x_total", comb_loto["combiner_full_all"]),
        }

    return dict(
        y_err=y_err,
        prompt_layers=prompt_layers,
        answer_layers=answer_layers,
        shuffled_layers=shuffled_layers,
        oof_signals=oof_signals,
        loto_signals=loto_signals,
    )


def _mean_within_tier_auroc(records, scores, y_err):
    vals = []
    for t in TIER_ORDER:
        idxs = [i for i, r in enumerate(records) if r["tier"] == t]
        if len(idxs) >= 4 and len(np.unique(y_err[idxs])) >= 2:
            vals.append(_safe_sub_auroc(scores[idxs], y_err[idxs]))
    return float(np.mean(vals)) if vals else 0.5


def export_tables(records, analysis, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    y_err = analysis["y_err"]
    p_layers = analysis["prompt_layers"]
    a_layers = analysis["answer_layers"]
    s_layers = analysis["shuffled_layers"]

    math_idx = [i for i, r in enumerate(records) if r["tier"] == "tier4_hard_math"]
    trap_idx = [i for i, r in enumerate(records) if r["tier"] == "tier5_trap"]

    # 1. layer_probes.csv
    lp_cols = [
        "depth", "prompt_auroc", "prompt_auprc", "prompt_aurc", "prompt_risk_at_80",
        "answer_auroc", "answer_auprc", "answer_aurc", "answer_risk_at_80",
        "shuffled_auroc", "prompt_math_auroc", "answer_math_auroc",
        "prompt_trap_auroc", "answer_trap_auroc",
    ]
    lp_rows = []
    for d in range(p_layers.shape[0]):
        sp = selective_summary(p_layers[d], y_err)
        sa = selective_summary(a_layers[d], y_err)
        ss = selective_summary(s_layers[d], y_err)
        lp_rows.append([
            d,
            _fmt(sp["auroc"]), _fmt(sp["auprc"]), _fmt(sp["aurc"]), _fmt(sp["risk_at_80"]),
            _fmt(sa["auroc"]), _fmt(sa["auprc"]), _fmt(sa["aurc"]), _fmt(sa["risk_at_80"]),
            _fmt(ss["auroc"]),
            _fmt(_safe_sub_auroc(p_layers[d, math_idx], y_err[math_idx])),
            _fmt(_safe_sub_auroc(a_layers[d, math_idx], y_err[math_idx])),
            _fmt(_safe_sub_auroc(p_layers[d, trap_idx], y_err[trap_idx])),
            _fmt(_safe_sub_auroc(a_layers[d, trap_idx], y_err[trap_idx])),
        ])
    write_csv(folder / "layer_probes.csv", lp_cols, lp_rows)

    # 2. indicators.csv
    ind_cols = [
        "protocol", "indicator", "family", "cost", "n", "errors", "base_error_rate",
        "auroc", "within_tier_auroc", "auprc", "aurc", "e_aurc",
        "risk_at_90", "risk_at_80", "risk_at_70",
        "cov_at_10pct_risk", "cov_at_5pct_risk", "cov_at_2pct_risk", "prob_ece",
    ]
    ind_rows = []
    for proto, sig_map in [("oof_5fold", analysis["oof_signals"]), ("loto_5tier", analysis["loto_signals"])]:
        for name, (family, cost, scores) in sig_map.items():
            s = selective_summary(scores, y_err)
            wt_auc = _mean_within_tier_auroc(records, scores, y_err)
            ind_rows.append([
                proto, name, family, cost, s["n"], s["errors"], _fmt(s["base_error_rate"]),
                _fmt(s["auroc"]), _fmt(wt_auc), _fmt(s["auprc"]), _fmt(s["aurc"]), _fmt(s["e_aurc"]),
                _fmt(s["risk_at_90"]), _fmt(s["risk_at_80"]), _fmt(s["risk_at_70"]),
                _fmt(s["cov_at_10pct_risk"]), _fmt(s["cov_at_5pct_risk"]), _fmt(s["cov_at_2pct_risk"]),
                _fmt(s["prob_ece"]),
            ])
    write_csv(folder / "indicators.csv", ind_cols, ind_rows)

    # 3. risk_coverage.csv
    rc_keys = [
        "random_control", "verbalized_doubt", "combiner_pregen",
        "sample_weighted_disagree", "token_min_risk", "probe_answer_late",
        "combiner_whitebox_1pass", "combiner_full_all",
    ]
    ora = oracle_risk_coverage(y_err)
    rc_cols = ["detector", "kept_count", "coverage", "selective_risk", "selective_accuracy"]
    rc_rows = []
    for k_i, (cov, rsk, acc) in enumerate(zip(ora["coverages"], ora["risks"], ora["accuracies"]), start=1):
        rc_rows.append(["oracle", k_i, _fmt(cov), _fmt(rsk), _fmt(acc)])
    for key in rc_keys:
        scores = analysis["oof_signals"][key][2]
        rc = risk_coverage_curve(scores, y_err)
        for cnt, cov, rsk, acc in zip(rc["kept_counts"], rc["coverages"], rc["risks"], rc["accuracies"]):
            rc_rows.append([key, int(cnt), _fmt(cov), _fmt(rsk), _fmt(acc)])
    write_csv(folder / "risk_coverage.csv", rc_cols, rc_rows)

    # 4. budgets.csv
    bud_cols = [
        "detector", "max_risk_budget", "coverage", "answered", "abstained",
        "kept_errors", "selective_risk", "selective_accuracy",
        "error_recall", "abstention_precision",
    ]
    bud_rows = []
    # Include Oracle operating points alongside real detectors
    oracle_scores = y_err.astype(np.float64)
    bud_detectors = [("oracle", oracle_scores)] + [
        (k, analysis["oof_signals"][k][2])
        for k in [
            "random_control", "verbalized_doubt", "combiner_pregen",
            "sample_weighted_disagree", "token_min_risk",
            "combiner_whitebox_1pass", "combiner_full_all",
        ]
    ]
    for det_name, sc in bud_detectors:
        for max_r in (0.02, 0.05, 0.10, 0.15):
            op = budget_operating_point(sc, y_err, max_r, min_coverage=0.05)
            bud_rows.append([
                det_name, _fmt(max_r, 2), _fmt(op["coverage"]), op["answered"], op["abstained"],
                _fmt(op["kept_errors"], 2), _fmt(op["selective_risk"]), _fmt(op["selective_accuracy"]),
                _fmt(op["error_recall"]), _fmt(op["abstention_precision"]),
            ])
    write_csv(folder / "budgets.csv", bud_cols, bud_rows)

    # 5. predictions_audit.csv
    wb_scores = analysis["oof_signals"]["combiner_whitebox_1pass"][2]
    full_scores = analysis["oof_signals"]["combiner_full_all"][2]
    pre_scores = analysis["oof_signals"]["combiner_pregen"][2]
    bb_scores = analysis["oof_signals"]["combiner_blackbox_multi"][2]

    # 80% coverage threshold on combiner_whitebox_1pass (abstain top 20% highest risk)
    k80 = max(1, min(len(y_err), int(round(0.80 * len(y_err)))))
    order_wb = np.argsort(wb_scores, kind="mergesort")
    kept_set_wb = set(order_wb[:k80].tolist())

    aud_cols = [
        "id", "tier", "correct", "error", "answer_tokens",
        "prompt_mean_surprisal", "prompt_last_entropy",
        "token_min_prob", "answer_min_margin", "answer_max_entropy",
        "sample_consistency", "sample_weighted", "semantic_entropy", "verbalized_conf",
        "risk_pregen", "risk_whitebox_1pass", "risk_blackbox_multi", "risk_full_all",
        "outcome_at_80cov_wb", "gold", "response",
    ]
    aud_rows = []
    for idx, r in enumerate(records):
        in_kept = idx in kept_set_wb
        if r["error"] == 0 and in_kept:
            tag = "kept_correct"
        elif r["error"] == 0 and not in_kept:
            tag = "false_alarm_abstained"
        elif r["error"] == 1 and not in_kept:
            tag = "caught_error_abstained"
        else:
            tag = "missed_confident_error"

        aud_rows.append([
            r["id"], r["tier"], r["correct"], r["error"], r["answer_tokens"],
            _fmt(r["prompt_mean_surprisal"]), _fmt(r["prompt_last_entropy"]),
            _fmt(r["token_min_prob"]), _fmt(r["answer_min_margin"]), _fmt(r["answer_max_entropy"]),
            _fmt(r["sample_consistency"]), _fmt(r["sample_weighted"]),
            _fmt(r["semantic_entropy"]), _fmt(r["verbalized_conf"]),
            _fmt(pre_scores[idx]), _fmt(wb_scores[idx]), _fmt(bb_scores[idx]), _fmt(full_scores[idx]),
            tag, r["gold"], r["response"],
        ])
    write_csv(folder / "predictions_audit.csv", aud_cols, aud_rows)


def _plot_layerwise_probes(records, analysis, folder):
    y_err = analysis["y_err"]
    p_layers = analysis["prompt_layers"]
    a_layers = analysis["answer_layers"]
    s_layers = analysis["shuffled_layers"]
    depths = np.arange(p_layers.shape[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8), layout="constrained")

    p_auc = [selective_summary(p_layers[d], y_err)["auroc"] for d in depths]
    a_auc = [selective_summary(a_layers[d], y_err)["auroc"] for d in depths]
    s_auc = [selective_summary(s_layers[d], y_err)["auroc"] for d in depths]

    ax1.plot(depths, a_auc, color=COLORS["blue"], lw=2.2, marker="o", markersize=3.5, label="Post-answer state probe (h_answer)")
    ax1.plot(depths, p_auc, color=COLORS["purple"], lw=2.0, marker="s", markersize=3.3, label="Pre-generation prompt probe (h_prompt)")
    ax1.plot(depths, s_auc, color=COLORS["gray"], lw=1.4, ls="--", label="Shuffled-label negative control")
    ax1.axhline(0.5, color="#222222", ls=":", lw=1.0)
    ax1.set_xlabel("Transformer depth (0 = token embedding, 28 = final RMSNorm)")
    ax1.set_ylabel("5-fold OOF Error AUROC")
    ax1.set_ylim(0.38, 1.04)
    ax1.set_title("Error-detection AUROC across all 29 representation depths")
    ax1.legend(loc="lower right", fontsize=8.2)

    math_idx = [i for i, r in enumerate(records) if r["tier"] == "tier4_hard_math"]
    trap_idx = [i for i, r in enumerate(records) if r["tier"] == "tier5_trap"]

    ax2.plot(depths, a_auc, color=COLORS["blue"], lw=2.0, label="Post-answer (all 240 prompts)")
    ax2.plot(depths, p_auc, color=COLORS["purple"], lw=1.8, ls="--", label="Pre-gen prompt (all 240 prompts)")
    if len(math_idx) >= 4 and len(np.unique(y_err[math_idx])) >= 2:
        p_math = [_safe_sub_auroc(p_layers[d, math_idx], y_err[math_idx]) for d in depths]
        a_math = [_safe_sub_auroc(a_layers[d, math_idx], y_err[math_idx]) for d in depths]
        ax2.plot(depths, a_math, color=COLORS["teal"], lw=1.9, label="Post-answer (within hard math)")
        ax2.plot(depths, p_math, color=COLORS["orange"], lw=1.7, ls=":", label="Pre-gen prompt (within hard math)")
    if len(trap_idx) >= 4 and len(np.unique(y_err[trap_idx])) >= 2:
        a_trap = [_safe_sub_auroc(a_layers[d, trap_idx], y_err[trap_idx]) for d in depths]
        ax2.plot(depths, a_trap, color=COLORS["gold"], lw=1.7, ls="-.", label="Post-answer (within traps)")
    ax2.axhline(0.5, color="#222222", ls=":", lw=1.0)
    ax2.set_xlabel("Transformer depth (0 = token embedding)")
    ax2.set_ylabel("Error AUROC")
    ax2.set_ylim(0.35, 1.05)
    ax2.set_title("Topic difficulty vs. instance-level error detection")
    ax2.legend(loc="lower right", fontsize=7.9)

    fig.savefig(folder / "01_layerwise_error_probes.png", dpi=145)
    plt.close(fig)


def _plot_single_signal_discrimination(analysis, folder):
    y_err = analysis["y_err"]
    sigs = analysis["oof_signals"]
    base_err = float(y_err.mean())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0), layout="constrained")
    show = [
        ("token_min_risk", "Lab 02: 1 - token_min_prob", COLORS["blue"], "-"),
        ("answer_min_margin_risk", "Lab 02: 1 - top2_min_margin", COLORS["teal"], "--"),
        ("probe_answer_late", "Lab 01: Post-answer hidden probe", COLORS["navy"], "-"),
        ("probe_prompt_late", "Lab 01: Pre-gen prompt probe (0 tok)", COLORS["purple"], "-."),
        ("sample_weighted_disagree", "Lab 03: 5-sample disagreement", COLORS["gold"], "-"),
        ("verbalized_doubt", "Lab 03: Verbalized doubt", COLORS["orange"], "--"),
        ("answer_length_baseline", "Control: Answer token length", COLORS["crimson"], ":"),
        ("shuffled_probe_L28", "Control: Shuffled-label probe", COLORS["gray"], ":"),
    ]

    for key, label, col, ls in show:
        sc = sigs[key][2]
        summ = selective_summary(sc, y_err)
        curv = discrimination_curves(sc, y_err)
        ax1.plot(curv["fpr"], curv["tpr"], color=col, ls=ls, lw=1.9, label=f"{label} ({summ['auroc']:.3f})")
        ax2.plot(curv["recall"], curv["precision"], color=col, ls=ls, lw=1.9, label=f"{label} ({summ['auprc']:.3f})")

    ax1.plot([0, 1], [0, 1], color="#333333", ls=":", lw=1.0)
    ax1.set_xlabel("False Positive Rate (valid answers flagged)")
    ax1.set_ylabel("True Positive Rate (errors caught)")
    ax1.set_title("Error ROC curves (AUROC)")
    ax1.legend(loc="lower right", fontsize=7.8)

    ax2.axhline(base_err, color="#333333", ls=":", lw=1.1, label=f"Base error prevalence ({base_err:.3f})")
    ax2.set_xlabel("Error Recall (fraction of all mistakes caught)")
    ax2.set_ylabel("Alarm Precision (fraction of abstentions that were wrong)")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("Error Precision-Recall curves (Error AUPRC)")
    ax2.legend(loc="lower left", fontsize=7.6)

    fig.savefig(folder / "02_single_signal_discrimination.png", dpi=145)
    plt.close(fig)


def _plot_risk_coverage_and_budgets(analysis, folder):
    y_err = analysis["y_err"]
    sigs = analysis["oof_signals"]
    ora = oracle_risk_coverage(y_err)
    base_err = float(y_err.mean())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), layout="constrained")

    # Panel 1: Risk-Coverage curves (plot from coverage >= 0.15 for clean visual scale)
    mask_o = ora["coverages"] >= 0.15
    ax1.axhline(base_err, color=COLORS["gray"], ls=":", lw=1.5, label=f"Random abstention ({base_err:.1%} flat)")
    ax1.axhline(0.05, color=COLORS["crimson"], ls="--", lw=1.0, alpha=0.65, label="5% target error budget")

    rc_lines = [
        ("verbalized_doubt", "Verbalized doubt (2x)", COLORS["orange"], "--", 1.7),
        ("combiner_pregen", "Tier A: Pre-Gen Gate (0 tok)", COLORS["purple"], "-.", 1.9),
        ("sample_weighted_disagree", "5-sample disagreement (5x)", COLORS["gold"], "-", 1.8),
        ("token_min_risk", "1 - token_min_prob (1x)", COLORS["teal"], "--", 1.9),
        ("combiner_whitebox_1pass", "Tier B: 1-Pass White-Box (1x)", COLORS["blue"], "-", 2.3),
        ("combiner_full_all", "Tier D: Full Labs 01-04 Fusion", COLORS["navy"], "-", 2.4),
    ]
    for key, lbl, col, ls, lw in rc_lines:
        rc = risk_coverage_curve(sigs[key][2], y_err)
        m = rc["coverages"] >= 0.15
        ax1.plot(rc["coverages"][m], rc["risks"][m], color=col, ls=ls, lw=lw, label=lbl)

    ax1.plot(ora["coverages"][mask_o], ora["risks"][mask_o], color="#111111", ls="--", lw=1.8, label="Oracle lower bound")
    ax1.set_xlim(0.15, 1.01)
    ax1.set_ylim(-0.008, max(0.32, base_err * 1.22))
    ax1.set_xlabel("Coverage (fraction of questions answered automatically)")
    ax1.set_ylabel("Selective error rate on answered questions")
    ax1.set_title("Risk-coverage abstention curves")
    ax1.legend(loc="upper left", fontsize=7.7)

    # Panel 2: Maximum safe coverage under <= 10%, <= 5%, <= 2% error budgets
    det_bars = [
        ("random_control", "Random\ncontrol"),
        ("verbalized_doubt", "Verbalized\n(2x)"),
        ("combiner_pregen", "Pre-Gen\n(0 tok)"),
        ("sample_weighted_disagree", "5-Sample\n(5x)"),
        ("token_min_risk", "Token min\n(1x)"),
        ("combiner_whitebox_1pass", "1-Pass\nWhite-Box"),
        ("combiner_full_all", "Full\nFusion"),
        ("__oracle__", "Oracle\nceiling"),
    ]
    x = np.arange(len(det_bars))
    w = 0.25
    budgets = [
        (0.10, "≤ 10% error budget", COLORS["teal"]),
        (0.05, "≤ 5% error budget", COLORS["blue"]),
        (0.02, "≤ 2% error budget", COLORS["navy"]),
    ]
    max_cov = 0.0
    for b_idx, (b_val, b_lbl, col) in enumerate(budgets):
        covs = []
        for k, _ in det_bars:
            sc = y_err.astype(np.float64) if k == "__oracle__" else sigs[k][2]
            c_pct = 100.0 * budget_operating_point(sc, y_err, b_val, min_coverage=0.05)["coverage"]
            covs.append(c_pct)
        max_cov = max(max_cov, max(covs, default=0.0))
        ax2.bar(x + (b_idx - 1) * w, covs, width=w, color=col, label=b_lbl)

    ax2.set_xticks(x, [nm for _, nm in det_bars], fontsize=8.1)
    ax2.set_ylim(0, max(95.0, max_cov * 1.24))
    ax2.set_ylabel("Maximum safe coverage (% of prompts answered)")
    ax2.set_title("Questions answered safely within strict error budgets")
    ax2.legend(loc="upper left", fontsize=8.1)

    fig.savefig(folder / "03_risk_coverage_abstention.png", dpi=145)
    plt.close(fig)


def _plot_combiners_and_shift(analysis, folder):
    y_err = analysis["y_err"]
    oof = analysis["oof_signals"]
    loto = analysis["loto_signals"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9), layout="constrained")

    compare_keys = [
        ("shuffled_probe_L28", "Shuffled\ncontrol"),
        ("combiner_pregen", "Tier A:\nPre-Gen (0t)"),
        ("combiner_blackbox_multi", "Tier C:\n5x Black-Box"),
        ("token_min_risk", "Best single:\nToken min"),
        ("combiner_whitebox_1pass", "Tier B:\n1x White-Box"),
        ("combiner_full_all", "Tier D:\nFull Fusion"),
    ]
    x1 = np.arange(len(compare_keys))
    w1 = 0.34
    auprcs = [selective_summary(oof[k][2], y_err)["auprc"] for k, _ in compare_keys]
    acc80s = [1.0 - selective_summary(oof[k][2], y_err)["risk_at_80"] for k, _ in compare_keys]

    ax1.bar(x1 - w1 / 2, auprcs, width=w1, color=COLORS["blue"], label="Error AUPRC (5-fold OOF)")
    ax1.bar(x1 + w1 / 2, acc80s, width=w1, color=COLORS["teal"], label="Selective Acc @ 80% coverage")
    ax1.set_xticks(x1, [nm for _, nm in compare_keys], fontsize=8.2)
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("Score / Accuracy")
    ax1.set_title("Single indicators vs. multi-signal deployment tiers")
    ax1.legend(loc="upper left", ncol=2, fontsize=8.0)

    if loto:
        shift_keys = [
            ("probe_prompt_late", "Prompt\nprobe"),
            ("probe_answer_late", "Answer\nprobe"),
            ("token_min_risk", "Token min\n(raw)"),
            ("combiner_pregen", "Tier A:\nPre-Gen"),
            ("combiner_whitebox_1pass", "Tier B:\n1x White-Box"),
            ("combiner_blackbox_multi", "Tier C:\n5x Black-Box"),
            ("combiner_full_all", "Tier D:\nFull Fusion"),
        ]
        x2 = np.arange(len(shift_keys))
        w2 = 0.34
        oof_ap = [selective_summary(oof[k][2], y_err)["auprc"] for k, _ in shift_keys]
        loto_ap = [selective_summary(loto[k][2], y_err)["auprc"] for k, _ in shift_keys]

        ax2.bar(x2 - w2 / 2, oof_ap, width=w2, color=COLORS["blue"], label="5-Fold Stratified CV")
        ax2.bar(x2 + w2 / 2, loto_ap, width=w2, color=COLORS["orange"], label="Leave-One-Tier-Out (unseen tier)")
        ax2.set_xticks(x2, [nm for _, nm in shift_keys], fontsize=8.1)
        ax2.set_ylim(0, 1.18)
        ax2.set_ylabel("Error AUPRC")
        ax2.set_title("Generalization to unseen difficulty tiers (LOTO)")
        ax2.legend(loc="upper left", fontsize=8.0)

    fig.savefig(folder / "04_combiners_and_domain_shift.png", dpi=145)
    plt.close(fig)


def _plot_failure_autopsy(records, analysis, folder):
    y_err = analysis["y_err"]
    wb_scores = analysis["oof_signals"]["combiner_whitebox_1pass"][2]
    sw_dis = analysis["oof_signals"]["sample_weighted_disagree"][2]

    k80 = max(1, min(len(y_err), int(round(0.80 * len(y_err)))))
    order_wb = np.argsort(wb_scores, kind="mergesort")
    kept_mask = np.zeros(len(y_err), dtype=bool)
    kept_mask[order_wb[:k80]] = True
    cut_thresh = float(wb_scores[order_wb[k80 - 1]])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9), layout="constrained")

    ok_mask = y_err == 0
    caught_mask = (y_err == 1) & (~kept_mask)
    missed_mask = (y_err == 1) & kept_mask

    ax1.scatter(
        wb_scores[ok_mask], sw_dis[ok_mask],
        color=COLORS["teal"], alpha=0.45, s=36, marker="o",
        label=f"Correct answers (n={int(ok_mask.sum())})",
    )
    ax1.scatter(
        wb_scores[caught_mask], sw_dis[caught_mask],
        color=COLORS["orange"], alpha=0.85, s=58, marker="^",
        label=f"Caught errors @ 80% cov (n={int(caught_mask.sum())})",
    )
    ax1.scatter(
        wb_scores[missed_mask], sw_dis[missed_mask],
        color=COLORS["crimson"], alpha=0.95, s=85, marker="*",
        label=f"Missed confident errors (n={int(missed_mask.sum())})",
    )
    ax1.axvline(cut_thresh, color=COLORS["blue"], ls="--", lw=1.4, label=f"80%-cov abstain gate (p={cut_thresh:.2f})")
    ax1.set_xlim(-0.03, 1.03)
    ax1.set_ylim(-0.04, 1.08)
    ax1.set_xlabel("Tier B: 1-Pass White-Box predicted error probability")
    ax1.set_ylabel("5-Sample semantic disagreement (1 - sample_weighted)")
    ax1.set_title("Where blind-spot mistakes hide: low white-box risk & high consensus")
    ax1.legend(loc="upper left", fontsize=7.9)

    present_tiers = [t for t in TIER_ORDER if any(r["tier"] == t for r in records)]
    xt = np.arange(len(present_tiers))
    caught_by_t = []
    missed_by_t = []
    for t in present_tiers:
        idxs = [i for i, r in enumerate(records) if r["tier"] == t]
        caught_by_t.append(int(sum(1 for i in idxs if caught_mask[i])))
        missed_by_t.append(int(sum(1 for i in idxs if missed_mask[i])))

    totals = [c + m for c, m in zip(caught_by_t, missed_by_t)]
    ax2.bar(xt, caught_by_t, width=0.52, color=COLORS["orange"], label="Errors caught (abstained in top 20% risk)")
    ax2.bar(xt, missed_by_t, width=0.52, bottom=caught_by_t, color=COLORS["crimson"], label="Residual errors kept @ 80% coverage")
    ax2.set_xticks(xt, [t.replace("_", "\n") for t in present_tiers], fontsize=8.5)
    ax2.set_ylim(0, max(10, max(totals, default=1) * 1.28))
    ax2.set_ylabel("Number of greedy mistakes")
    ax2.set_title("Mistakes caught vs. slipping through at 80% coverage")
    ax2.legend(loc="upper left", fontsize=8.1)

    fig.savefig(folder / "05_hard_failure_autopsy.png", dpi=145)
    plt.close(fig)


def render_all(records, prompt_cube, answer_cube, folder):
    analysis = evaluate_all_selective(records, prompt_cube, answer_cube)
    export_tables(records, analysis, folder)
    _plot_layerwise_probes(records, analysis, folder)
    _plot_single_signal_discrimination(analysis, folder)
    _plot_risk_coverage_and_budgets(analysis, folder)
    _plot_combiners_and_shift(analysis, folder)
    _plot_failure_autopsy(records, analysis, folder)
    return analysis
