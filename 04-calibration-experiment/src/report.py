"""Export Lab 04 calibration CSV tables and render five experiment figures."""
import csv
import math

import matplotlib.pyplot as plt
import numpy as np

from .metrics import calibration_summary, equal_width_bins
from .recalibrate import (
    TEMP_GRID,
    BaseRateCalibrator,
    IsotonicCalibrator,
    PlattCalibrator,
    ScalarTempCalibrator,
    fit_lm_head_temperature,
    lm_head_probs_at_temp_idx,
    oof_recalibrate,
    split_recalibrate,
)

COLORS = {
    "blue": "#14659c",
    "orange": "#c74a23",
    "teal": "#008473",
    "purple": "#6b4c9a",
    "gold": "#d18f00",
    "gray": "#6e7781",
}

TIER_ORDER = (
    "tier1_easy",
    "tier2_medium",
    "tier3_hard_fact",
    "tier4_hard_math",
    "tier5_trap",
)

ESTIMATORS = (
    ("token_geom_prob", "Token geom. prob", "geom"),
    ("token_min_prob", "Token min prob", "min"),
    ("seq_raw_prob", "Raw sequence prob", None),
    ("sample_consistency", "Sample vote share (K=5)", None),
    ("sample_weighted", "Weighted sample share", None),
    ("verbalized_conf", "Verbalized 0-100%", None),
)


def clean_text(text):
    return (
        str(text)
        .replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )


def _fmt(val, digits=4):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    return f"{val:.{digits}f}"


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def evaluate_all_calibration(records):
    """Run 5-fold OOF recalibration, 50/50 split check, and easy<->hard difficulty shift."""
    labels = np.array([r["correct"] for r in records], dtype=np.float64)
    curves = [r["temp_curve"] for r in records]

    oof_by_est = {}
    diag_by_est = {}
    split_by_est = {}

    for key, _, lm_agg in ESTIMATORS:
        raw_p = np.array([r[key] for r in records], dtype=np.float64)
        tc = curves if lm_agg is not None else None
        oof_preds, diag = oof_recalibrate(raw_p, labels, temp_curves=tc, lm_agg=lm_agg or "geom")
        oof_by_est[key] = oof_preds
        diag_by_est[key] = diag
        if len(records) >= 20 and len(np.unique(labels)) == 2:
            sp_preds, sp_y = split_recalibrate(raw_p, labels, temp_curves=tc, lm_agg=lm_agg or "geom")
            split_by_est[key] = (sp_preds, sp_y)

    # Difficulty shift: Easy/Medium (tiers 1-2) <-> Hard/Trap (tiers 3-5)
    easy_idx = [i for i, r in enumerate(records) if r["tier"] in ("tier1_easy", "tier2_medium")]
    hard_idx = [i for i, r in enumerate(records) if r["tier"] not in ("tier1_easy", "tier2_medium")]
    shift_rows = []
    if len(easy_idx) >= 6 and len(hard_idx) >= 6:
        for direction_name, tr_idx, te_idx in [
            ("easy_to_hard", easy_idx, hard_idx),
            ("hard_to_easy", hard_idx, easy_idx),
        ]:
            y_tr = labels[tr_idx]
            y_te = labels[te_idx]
            if len(np.unique(y_tr)) < 2:
                continue
            for key, _, lm_agg in [
                ("token_geom_prob", "Token geom. prob", "geom"),
                ("token_min_prob", "Token min prob", "min"),
                ("sample_weighted", "Weighted sample share", None),
                ("verbalized_conf", "Verbalized 0-100%", None),
            ]:
                raw_all = np.array([r[key] for r in records], dtype=np.float64)
                p_tr, p_te = raw_all[tr_idx], raw_all[te_idx]

                variants = [("raw", p_te)]
                if lm_agg is not None:
                    tr_c = [curves[i] for i in tr_idx]
                    te_c = [curves[i] for i in te_idx]
                    info = fit_lm_head_temperature(tr_c, y_tr, agg=lm_agg)
                    variants.append(("lm_head_temp", lm_head_probs_at_temp_idx(te_c, info["best_idx"], agg=lm_agg)))
                variants.append(("scalar_temp", ScalarTempCalibrator().fit(p_tr, y_tr).predict(p_te)))
                variants.append(("platt", PlattCalibrator().fit(p_tr, y_tr).predict(p_te)))
                variants.append(("isotonic", IsotonicCalibrator().fit(p_tr, y_tr).predict(p_te)))

                for m_name, pred_te in variants:
                    s = calibration_summary(pred_te, y_te)
                    shift_rows.append(dict(
                        direction=direction_name,
                        estimator=key,
                        method=m_name,
                        summary=s,
                    ))

    return dict(
        labels=labels,
        curves=curves,
        oof=oof_by_est,
        diagnostics=diag_by_est,
        split50=split_by_est,
        shift=shift_rows,
    )


def export_tables(records, analysis, folder):
    folder.mkdir(parents=True, exist_ok=True)
    labels = analysis["labels"]
    oof = analysis["oof"]
    diag = analysis["diagnostics"]

    # 1. predictions.csv
    pred_cols = [
        "id", "tier", "correct", "full_tokens", "answer_tokens",
        "token_geom_prob", "token_min_prob", "seq_raw_prob",
        "sample_consistency", "sample_weighted", "verbalized_conf",
        "oof_geom_lm_temp", "oof_geom_platt", "oof_geom_iso",
        "oof_min_lm_temp", "oof_min_platt",
        "oof_sample_weighted_platt", "oof_verbalized_platt", "oof_base_rate",
        "gold", "response",
    ]
    pred_rows = []
    for i, r in enumerate(records):
        pred_rows.append([
            r["id"], r["tier"], r["correct"], r["full_tokens"], r["answer_tokens"],
            _fmt(r["token_geom_prob"]), _fmt(r["token_min_prob"]), _fmt(r["seq_raw_prob"]),
            _fmt(r["sample_consistency"]), _fmt(r["sample_weighted"]), _fmt(r["verbalized_conf"]),
            _fmt(oof["token_geom_prob"]["lm_head_temp"][i]),
            _fmt(oof["token_geom_prob"]["platt"][i]),
            _fmt(oof["token_geom_prob"]["isotonic"][i]),
            _fmt(oof["token_min_prob"]["lm_head_temp"][i]),
            _fmt(oof["token_min_prob"]["platt"][i]),
            _fmt(oof["sample_weighted"]["platt"][i]),
            _fmt(oof["verbalized_conf"]["platt"][i]),
            _fmt(oof["token_geom_prob"]["base_rate"][i]),
            r["gold"], clean_text(r["response"]),
        ])
    write_csv(folder / "predictions.csv", pred_cols, pred_rows)

    # 2. calibration_summary.csv & 3. reliability_bins.csv
    sum_cols = [
        "protocol", "estimator", "method", "n", "accuracy", "mean_conf",
        "overconfidence", "ece", "adaptive_ece", "mce", "brier",
        "reliability", "resolution", "uncertainty", "nll", "auroc", "param_note",
    ]
    sum_rows = []
    bin_cols = [
        "estimator", "method", "bin_idx", "low", "high",
        "count", "weight", "mean_conf", "accuracy", "gap",
    ]
    bin_rows = []

    for key, _, lm_agg in ESTIMATORS:
        methods = ["raw"]
        if lm_agg is not None:
            methods.append("lm_head_temp")
        methods.extend(["scalar_temp", "platt", "isotonic"])

        d_info = diag[key]
        for m_name in methods:
            preds = oof[key][m_name]
            s = calibration_summary(preds, labels)
            note = ""
            if m_name == "lm_head_temp":
                note = f"T_lm={d_info.get('mean_lm_head_temp', 1.0):.3f}"
            elif m_name == "scalar_temp":
                note = f"T_odd={d_info['mean_scalar_temp']:.3f}"
            elif m_name == "platt":
                note = f"a={d_info['mean_platt_slope']:.2f},b={d_info['mean_platt_intercept']:+.2f}"

            sum_rows.append([
                "oof_5fold", key, m_name, s["n"],
                _fmt(s["accuracy"]), _fmt(s["mean_conf"]), _fmt(s["overconfidence"]),
                _fmt(s["ece"]), _fmt(s["adaptive_ece"]), _fmt(s["mce"]),
                _fmt(s["brier"]), _fmt(s["reliability"]), _fmt(s["resolution"]),
                _fmt(s["uncertainty"]), _fmt(s["nll"]), _fmt(s["auroc"]), note,
            ])

            for b in equal_width_bins(preds, labels, n_bins=10):
                bin_rows.append([
                    key, m_name, b["bin_idx"], _fmt(b["low"], 2), _fmt(b["high"], 2),
                    b["count"], _fmt(b["weight"]), _fmt(b["mean_conf"]),
                    _fmt(b["accuracy"]), _fmt(b["gap"]),
                ])

        if key in analysis["split50"]:
            sp_preds, sp_y = analysis["split50"][key]
            for m_name in ("raw", "platt"):
                s_sp = calibration_summary(sp_preds[m_name], sp_y)
                sum_rows.append([
                    "split_50_50", key, m_name, s_sp["n"],
                    _fmt(s_sp["accuracy"]), _fmt(s_sp["mean_conf"]), _fmt(s_sp["overconfidence"]),
                    _fmt(s_sp["ece"]), _fmt(s_sp["adaptive_ece"]), _fmt(s_sp["mce"]),
                    _fmt(s_sp["brier"]), _fmt(s_sp["reliability"]), _fmt(s_sp["resolution"]),
                    _fmt(s_sp["uncertainty"]), _fmt(s_sp["nll"]), _fmt(s_sp["auroc"]), "",
                ])

    # Add constant base-rate negative control row
    br_preds = oof["token_geom_prob"]["base_rate"]
    s_br = calibration_summary(br_preds, labels)
    sum_rows.append([
        "oof_5fold", "base_rate_control", "constant", s_br["n"],
        _fmt(s_br["accuracy"]), _fmt(s_br["mean_conf"]), _fmt(s_br["overconfidence"]),
        _fmt(s_br["ece"]), _fmt(s_br["adaptive_ece"]), _fmt(s_br["mce"]),
        _fmt(s_br["brier"]), _fmt(s_br["reliability"]), _fmt(s_br["resolution"]),
        _fmt(s_br["uncertainty"]), _fmt(s_br["nll"]), _fmt(s_br["auroc"]), "prior_only",
    ])

    write_csv(folder / "calibration_summary.csv", sum_cols, sum_rows)
    write_csv(folder / "reliability_bins.csv", bin_cols, bin_rows)

    # 4. tiers.csv
    tier_cols = [
        "tier", "questions", "correct", "accuracy",
        "mean_token_geom_prob", "mean_token_min_prob", "mean_seq_raw_prob",
        "mean_sample_weighted", "mean_verbalized_conf",
        "ece_token_geom", "ece_sample_weighted", "ece_verbalized",
        "ece_platt_token_geom",
    ]
    tier_rows = []
    for tier in TIER_ORDER:
        idxs = [i for i, r in enumerate(records) if r["tier"] == tier]
        if not idxs:
            continue
        yt = labels[idxs]
        g_p = np.array([records[i]["token_geom_prob"] for i in idxs])
        m_p = np.array([records[i]["token_min_prob"] for i in idxs])
        r_p = np.array([records[i]["seq_raw_prob"] for i in idxs])
        sw_p = np.array([records[i]["sample_weighted"] for i in idxs])
        vb_p = np.array([records[i]["verbalized_conf"] for i in idxs])
        pl_g = oof["token_geom_prob"]["platt"][idxs]

        tier_rows.append([
            tier, len(idxs), int(yt.sum()), _fmt(float(yt.mean())),
            _fmt(float(g_p.mean())), _fmt(float(m_p.mean())), _fmt(float(r_p.mean())),
            _fmt(float(sw_p.mean())), _fmt(float(vb_p.mean())),
            _fmt(calibration_summary(g_p, yt)["ece"]),
            _fmt(calibration_summary(sw_p, yt)["ece"]),
            _fmt(calibration_summary(vb_p, yt)["ece"]),
            _fmt(calibration_summary(pl_g, yt)["ece"]),
        ])
    write_csv(folder / "tiers.csv", tier_cols, tier_rows)

    # 5. domain_shift.csv
    shift_cols = [
        "direction", "estimator", "method", "n_test", "test_accuracy",
        "mean_conf", "overconfidence", "ece", "adaptive_ece", "brier", "nll", "auroc",
    ]
    sh_rows = []
    for item in analysis["shift"]:
        s = item["summary"]
        sh_rows.append([
            item["direction"], item["estimator"], item["method"],
            s["n"], _fmt(s["accuracy"]), _fmt(s["mean_conf"]),
            _fmt(s["overconfidence"]), _fmt(s["ece"]), _fmt(s["adaptive_ece"]),
            _fmt(s["brier"]), _fmt(s["nll"]), _fmt(s["auroc"]),
        ])
    write_csv(folder / "domain_shift.csv", shift_cols, sh_rows)


def _plot_raw_reliability(records, analysis, folder):
    labels = analysis["labels"]
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.2), layout="constrained")

    for ax, (key, title, _) in zip(axes.ravel(), ESTIMATORS):
        p = np.array([r[key] for r in records], dtype=np.float64)
        s = calibration_summary(p, labels, n_bins=10)
        bins = equal_width_bins(p, labels, n_bins=10)

        centers = [b["center"] for b in bins]
        accs = [b["accuracy"] if b["count"] > 0 else 0.0 for b in bins]
        confs = [b["mean_conf"] if b["count"] > 0 else 0.0 for b in bins]
        weights = [b["weight"] for b in bins]

        ax.plot([0, 1], [0, 1], color="#222222", ls="--", lw=1.1, label="Perfect calibration")
        # Background sample share in light gray
        ax.bar(centers, weights, width=0.088, color="#e1e4e8", edgecolor="none", zorder=1, label="Bin share")

        for b, c_x, ac, cf in zip(bins, centers, accs, confs):
            if b["count"] == 0:
                continue
            ax.bar(c_x, ac, width=0.072, color=COLORS["blue"], alpha=0.82, zorder=2)
            gap_col = COLORS["orange"] if cf > ac else COLORS["teal"]
            lo_g, hi_g = min(ac, cf), max(ac, cf)
            ax.bar(
                c_x, hi_g - lo_g, bottom=lo_g, width=0.072,
                color=gap_col, alpha=0.42, edgecolor=gap_col, lw=0.8, zorder=3,
            )

        non_empty = [b for b in bins if b["count"] > 0]
        if non_empty:
            ax.plot(
                [b["mean_conf"] for b in non_empty],
                [b["accuracy"] for b in non_empty],
                color="#111111", marker="o", markersize=4, lw=1.3, zorder=4,
            )

        sign_txt = f"{s['overconfidence']:+.3f}"
        ax.set_title(
            f"{title}\nECE={s['ece']:.3f} | Gap={sign_txt} | Brier={s['brier']:.3f}",
            fontsize=9.6,
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("Predicted confidence", fontsize=8.8)
        ax.set_ylabel("Empirical accuracy", fontsize=8.8)

    fig.savefig(folder / "01_raw_reliability.png", dpi=145)
    plt.close(fig)


def _plot_brier_decomposition(records, analysis, folder):
    labels = analysis["labels"]
    oof = analysis["oof"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), layout="constrained")

    items_plot = [
        ("Base-rate prior", oof["token_geom_prob"]["base_rate"]),
        *[(title, np.array([r[k] for r in records])) for k, title, _ in ESTIMATORS],
    ]
    names = [x[0] for x in items_plot]
    rels = [calibration_summary(x[1], labels)["reliability"] for x in items_plot]
    ress = [calibration_summary(x[1], labels)["resolution"] for x in items_plot]
    briers = [calibration_summary(x[1], labels)["brier"] for x in items_plot]

    y = np.arange(len(names))
    h = 0.36
    ax1.barh(y + h / 2, rels, height=h, color=COLORS["orange"], label="Reliability penalty (lower = better)")
    ax1.barh(y - h / 2, ress, height=h, color=COLORS["teal"], label="Resolution / sharpness (higher = better)")
    ax1.set_yticks(y, [f"{nm}\n(Brier={br:.3f})" for nm, br in zip(names, briers)], fontsize=8.4)
    ax1.set_xlabel("Component contribution to Brier score")
    ax1.set_title("Murphy Brier decomposition: reliability vs. sharpness")
    ax1.legend(loc="lower right", fontsize=8.2)

    present_tiers = [t for t in TIER_ORDER if any(r["tier"] == t for r in records)]
    xt = np.arange(len(present_tiers))
    tier_labels = [t.replace("_", "\n") for t in present_tiers]

    acc_t = [float(np.mean([r["correct"] for r in records if r["tier"] == t])) for t in present_tiers]
    geom_t = [float(np.mean([r["token_geom_prob"] for r in records if r["tier"] == t])) for t in present_tiers]
    sw_t = [float(np.mean([r["sample_weighted"] for r in records if r["tier"] == t])) for t in present_tiers]
    vb_t = [float(np.mean([r["verbalized_conf"] for r in records if r["tier"] == t])) for t in present_tiers]
    raw_t = [float(np.mean([r["seq_raw_prob"] for r in records if r["tier"] == t])) for t in present_tiers]

    ax2.plot(xt, acc_t, marker="o", lw=2.5, color="#111111", label="Actual empirical accuracy")
    ax2.plot(xt, vb_t, marker="^", lw=1.9, ls="--", color=COLORS["orange"], label="Verbalized 0-100%")
    ax2.plot(xt, geom_t, marker="s", lw=1.9, color=COLORS["blue"], label="Token geom. prob")
    ax2.plot(xt, sw_t, marker="D", lw=1.9, color=COLORS["teal"], label="Weighted sample share")
    ax2.plot(xt, raw_t, marker="v", lw=1.8, ls=":", color=COLORS["purple"], label="Raw sequence prob")
    ax2.set_xticks(xt, tier_labels, fontsize=8.5)
    ax2.set_ylim(0, 1.06)
    ax2.set_ylabel("Mean probability / accuracy")
    ax2.set_title("Confidence vs. accuracy across 5 difficulty tiers")
    ax2.legend(loc="lower left", fontsize=8.0)

    fig.savefig(folder / "02_brier_decomposition.png", dpi=145)
    plt.close(fig)


def _plot_posthoc_recalibration(records, analysis, folder):
    labels = analysis["labels"]
    curves = analysis["curves"]
    oof = analysis["oof"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.7), layout="constrained")

    # Panel 1: Exact lm_head temperature curve (NLL & ECE vs T)
    nlls, eces = [], []
    for idx in range(len(TEMP_GRID)):
        pt = lm_head_probs_at_temp_idx(curves, idx, agg="geom")
        st = calibration_summary(pt, labels)
        nlls.append(st["nll"])
        eces.append(st["ece"])

    best_idx = int(np.argmin(nlls))
    t_star = float(TEMP_GRID[best_idx])
    ax1.plot(TEMP_GRID, nlls, color=COLORS["blue"], lw=2.0, label="Binary NLL")
    ax1.plot(TEMP_GRID, eces, color=COLORS["teal"], lw=2.0, ls="--", label="10-bin ECE")
    ax1.axvline(1.0, color=COLORS["gray"], ls=":", lw=1.2, label="Unscaled (T=1.00)")
    ax1.axvline(t_star, color=COLORS["orange"], ls="--", lw=1.5, label=f"Optimal T*={t_star:.2f}")
    ax1.set_xlim(0.25, 6.0)
    ax1.set_ylim(0, min(max(max(nlls[:65]), 1.2), 2.2))
    ax1.set_xlabel("lm_head softmax temperature T")
    ax1.set_ylabel("Loss / Calibration error")
    ax1.set_title("White-box lm_head temperature scaling")
    ax1.legend(loc="upper right", fontsize=7.9)

    # Panel 2: Reliability curves before vs after OOF recalibration on token_geom_prob
    ax2.plot([0, 1], [0, 1], color="#222222", ls="--", lw=1.1, label="Perfect")
    for m_key, lbl, col, mk in [
        ("raw", "Raw token geom.", COLORS["orange"], "^"),
        ("lm_head_temp", "lm_head Temp (OOF)", COLORS["blue"], "o"),
        ("platt", "Platt logistic (OOF)", COLORS["teal"], "s"),
        ("isotonic", "Isotonic (OOF)", COLORS["purple"], "D"),
    ]:
        bins = [b for b in equal_width_bins(oof["token_geom_prob"][m_key], labels, 10) if b["count"] >= 3]
        if bins:
            ax2.plot(
                [b["mean_conf"] for b in bins],
                [b["accuracy"] for b in bins],
                color=col, marker=mk, lw=1.9, markersize=4.5, label=lbl,
            )
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1.03)
    ax2.set_xlabel("Predicted confidence (held-out OOF)")
    ax2.set_ylabel("Empirical accuracy")
    ax2.set_title("Token geom. prob: raw vs. recalibrated")
    ax2.legend(loc="upper left", fontsize=7.9)

    # Panel 3: Adaptive ECE before vs after Platt & Isotonic across estimators
    show_ests = [
        ("token_geom_prob", "Token geom."),
        ("token_min_prob", "Token min"),
        ("seq_raw_prob", "Raw seq."),
        ("sample_weighted", "Sample wtd."),
        ("verbalized_conf", "Verbalized"),
    ]
    xe = np.arange(len(show_ests))
    w = 0.25
    raw_ae = [calibration_summary(oof[k]["raw"], labels)["adaptive_ece"] for k, _ in show_ests]
    plt_ae = [calibration_summary(oof[k]["platt"], labels)["adaptive_ece"] for k, _ in show_ests]
    iso_ae = [calibration_summary(oof[k]["isotonic"], labels)["adaptive_ece"] for k, _ in show_ests]

    ax3.bar(xe - w, raw_ae, width=w, color=COLORS["orange"], label="Raw")
    ax3.bar(xe, plt_ae, width=w, color=COLORS["teal"], label="Platt (OOF)")
    ax3.bar(xe + w, iso_ae, width=w, color=COLORS["purple"], label="Isotonic (OOF)")
    ax3.set_xticks(xe, [nm for _, nm in show_ests], fontsize=8.3)
    ax3.set_ylabel("Held-out Adaptive ECE")
    ax3.set_title("Miscalibration reduced on held-out folds")
    ax3.legend(loc="upper left", fontsize=8.0)

    fig.savefig(folder / "03_posthoc_recalibration.png", dpi=145)
    plt.close(fig)


def _plot_difficulty_shift(analysis, folder):
    shift = analysis["shift"]
    if not shift:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7), layout="constrained")

    for ax, direction, title in [
        (ax1, "easy_to_hard", "Trained on Easy/Med → Tested on Hard/Trap"),
        (ax2, "hard_to_easy", "Trained on Hard/Trap → Tested on Easy/Med"),
    ]:
        sub = [x for x in shift if x["direction"] == direction]
        ests = ["token_geom_prob", "token_min_prob", "sample_weighted", "verbalized_conf"]
        est_names = ["Token\ngeom.", "Token\nmin", "Sample\nweighted", "Verbalized\n0-100%"]
        methods = [
            ("raw", "Raw", COLORS["orange"]),
            ("scalar_temp", "1-param Temp", COLORS["blue"]),
            ("platt", "2-param Platt", COLORS["teal"]),
            ("isotonic", "Isotonic", COLORS["purple"]),
        ]
        x = np.arange(len(ests))
        w = 0.19
        max_v = 0.0
        for m_idx, (m_key, m_lbl, col) in enumerate(methods):
            vals = []
            for ek in ests:
                found = [it["summary"]["ece"] for it in sub if it["estimator"] == ek and it["method"] == m_key]
                vals.append(found[0] if found else 0.0)
            max_v = max(max_v, max(vals, default=0.0))
            ax.bar(x + (m_idx - 1.5) * w, vals, width=w, color=col, label=m_lbl)
        ax.set_xticks(x, est_names, fontsize=8.6)
        ax.set_ylim(0, max(0.36, max_v * 1.28))
        ax.set_ylabel("Out-of-domain test ECE")
        ax.set_title(title, fontsize=9.8)
        ax.legend(loc="upper left", ncol=2, fontsize=7.9)

    fig.savefig(folder / "04_difficulty_shift.png", dpi=145)
    plt.close(fig)


def _plot_calibration_vs_discrimination(analysis, folder):
    labels = analysis["labels"]
    oof = analysis["oof"]
    fig, ax = plt.subplots(figsize=(9.4, 5.4), layout="constrained")

    est_colors = {
        "token_geom_prob": COLORS["blue"],
        "token_min_prob": COLORS["teal"],
        "seq_raw_prob": COLORS["purple"],
        "sample_consistency": COLORS["gold"],
        "sample_weighted": "#1f78b4",
        "verbalized_conf": COLORS["orange"],
    }

    for key, title, _ in ESTIMATORS:
        s_raw = calibration_summary(oof[key]["raw"], labels)
        s_plt = calibration_summary(oof[key]["platt"], labels)
        col = est_colors[key]

        ax.scatter(s_raw["adaptive_ece"], s_raw["auroc"], color=col, marker="o", s=70, alpha=0.55)
        ax.scatter(s_plt["adaptive_ece"], s_plt["auroc"], color=col, marker="D", s=85, label=f"{title} (raw → Platt)")
        ax.annotate(
            "",
            xy=(s_plt["adaptive_ece"], s_plt["auroc"]),
            xytext=(s_raw["adaptive_ece"], s_raw["auroc"]),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.6),
        )

    s_br = calibration_summary(oof["token_geom_prob"]["base_rate"], labels)
    ax.scatter(
        s_br["adaptive_ece"], s_br["auroc"],
        color="#111111", marker="X", s=110,
        label="Base-rate control (calibrated, 0.50 AUROC)",
    )
    ax.axhline(0.5, color="#333333", ls=":", lw=1.0)
    ax.set_xlabel("Held-out Adaptive ECE (lower / further left = better calibrated)")
    ax.set_ylabel("AUROC (higher = better error discrimination)")
    ax.set_title("Post-hoc recalibration fixes probability honesty without creating new ranking signal")
    ax.legend(loc="lower right", fontsize=8.3)

    fig.savefig(folder / "05_calibration_vs_discrimination.png", dpi=145)
    plt.close(fig)


def render_all(records, folder):
    analysis = evaluate_all_calibration(records)
    export_tables(records, analysis, folder)
    _plot_raw_reliability(records, analysis, folder)
    _plot_brier_decomposition(records, analysis, folder)
    _plot_posthoc_recalibration(records, analysis, folder)
    _plot_difficulty_shift(analysis, folder)
    _plot_calibration_vs_discrimination(analysis, folder)
    return analysis
