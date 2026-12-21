"""Selective prediction metrics: Error AUROC, Error AUPRC, Risk-Coverage, AURC, E-AURC, and risk budgets."""
import math
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def validate_risk_labels(risk_scores, error_labels):
    """Validate 1D finite risk scores (higher = more likely error) and binary error labels (1 = error)."""
    r = np.asarray(risk_scores, dtype=np.float64)
    y = np.asarray(error_labels, dtype=np.float64)
    if r.ndim != 1 or y.ndim != 1 or len(r) == 0 or len(r) != len(y):
        raise ValueError(f"Expected non-empty 1D risk_scores and error_labels of equal length, got {r.shape} vs {y.shape}")
    if not np.isfinite(r).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite risk scores or error labels")
    if not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("error_labels must be binary {0, 1} where 1 indicates an error")
    return r, y


def expected_sorted_errors(risk_scores, error_labels):
    """Sort items from lowest risk (keep first) to highest risk (abstain first) with tie-averaging.

    Averaging binary error labels within exact risk ties guarantees that Risk-Coverage curves, AURC,
    and fixed-coverage risks are 100% invariant to input row permutations (e.g., constant predictors
    yield an exact flat horizontal risk curve equal to the base error rate).
    """
    r, y = validate_risk_labels(risk_scores, error_labels)
    u_vals, inv = np.unique(r, return_inverse=True)
    sorted_err = np.empty(len(r), dtype=np.float64)
    sorted_risk = np.empty(len(r), dtype=np.float64)
    cursor = 0
    for u_idx, val in enumerate(u_vals):
        mask = inv == u_idx
        cnt = int(mask.sum())
        mean_err = float(y[mask].mean())
        sorted_err[cursor : cursor + cnt] = mean_err
        sorted_risk[cursor : cursor + cnt] = float(val)
        cursor += cnt
    return sorted_risk, sorted_err


def risk_coverage_curve(risk_scores, error_labels):
    """Compute tie-invariant Selective Risk and Selective Accuracy across all coverages k/N."""
    _, sorted_err = expected_sorted_errors(risk_scores, error_labels)
    n = len(sorted_err)
    kept = np.arange(1, n + 1, dtype=np.float64)
    cum_errors = np.cumsum(sorted_err)
    risks = cum_errors / kept
    coverages = kept / float(n)
    return dict(
        coverages=coverages,
        risks=risks,
        accuracies=1.0 - risks,
        kept_counts=kept.astype(int),
        cum_errors=cum_errors,
    )


def oracle_risk_coverage(error_labels):
    """Exact clairvoyant lower-bound curve: keeps all correct answers first, then errors."""
    y = np.asarray(error_labels, dtype=np.float64)
    if y.ndim != 1 or len(y) == 0 or not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("error_labels must be non-empty 1D binary {0, 1}")
    n = len(y)
    n_err = int(round(float(y.sum())))
    n_ok = n - n_err
    sorted_oracle = np.concatenate([np.zeros(n_ok, dtype=np.float64), np.ones(n_err, dtype=np.float64)])
    kept = np.arange(1, n + 1, dtype=np.float64)
    cum_err = np.cumsum(sorted_oracle)
    risks = cum_err / kept
    return dict(
        coverages=kept / float(n),
        risks=risks,
        accuracies=1.0 - risks,
        aurc=float(np.mean(risks)),
    )


def risk_at_coverage(risk_scores, error_labels, target_coverage):
    """Return selective error rate when answering the lowest-risk `target_coverage` fraction of items."""
    if not (0.0 < float(target_coverage) <= 1.0):
        raise ValueError(f"target_coverage must lie in (0, 1], got {target_coverage}")
    rc = risk_coverage_curve(risk_scores, error_labels)
    n = len(rc["risks"])
    k = max(1, min(n, int(round(float(target_coverage) * n))))
    return float(rc["risks"][k - 1])


def budget_operating_point(risk_scores, error_labels, max_risk, min_coverage=0.05):
    """Find the maximum coverage achievable while keeping selective error rate <= max_risk."""
    _, y = validate_risk_labels(risk_scores, error_labels)
    rc = risk_coverage_curve(risk_scores, y)
    n = len(y)
    total_err = float(y.sum())
    min_k = max(1, int(math.ceil(float(min_coverage) * n - 1e-12)))

    valid_ks = [k for k in range(min_k, n + 1) if rc["risks"][k - 1] <= float(max_risk) + 1e-12]
    if not valid_ks:
        return dict(
            max_risk=float(max_risk),
            coverage=0.0,
            answered=0,
            abstained=n,
            kept_errors=0.0,
            selective_risk=0.0,
            selective_accuracy=1.0,
            error_recall=1.0 if total_err > 0 else 0.0,
            abstention_precision=(total_err / n) if n > 0 else 0.0,
        )

    best_k = max(valid_ks)
    kept_err = float(rc["cum_errors"][best_k - 1])
    caught_err = max(0.0, total_err - kept_err)
    abstained = n - best_k
    sel_risk = float(rc["risks"][best_k - 1])
    return dict(
        max_risk=float(max_risk),
        coverage=best_k / float(n),
        answered=int(best_k),
        abstained=int(abstained),
        kept_errors=kept_err,
        selective_risk=sel_risk,
        selective_accuracy=1.0 - sel_risk,
        error_recall=(caught_err / total_err) if total_err > 0 else 0.0,
        abstention_precision=(caught_err / abstained) if abstained > 0 else 0.0,
    )


def probability_ece(probs, error_labels, n_bins=10):
    """Compute 10-bin Expected Calibration Error if risk scores are valid probabilities on [0, 1]."""
    r, y = validate_risk_labels(probs, error_labels)
    if (r < -1e-6).any() or (r > 1.0 + 1e-6).any():
        return float("nan")
    p = np.clip(r, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    for idx in range(int(n_bins)):
        lo, hi = edges[idx], edges[idx + 1]
        mask = ((p >= lo) & (p <= hi)) if idx == int(n_bins) - 1 else ((p >= lo) & (p < hi))
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / len(p)) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def discrimination_curves(risk_scores, error_labels):
    """Return ROC and Precision-Recall curve coordinates for plotting."""
    r, y = validate_risk_labels(risk_scores, error_labels)
    if len(np.unique(y)) < 2 or np.std(r) < 1e-12:
        prev = float(y.mean())
        return dict(
            fpr=np.array([0.0, 1.0]),
            tpr=np.array([0.0, 1.0]),
            recall=np.array([0.0, 1.0]),
            precision=np.array([prev, prev]),
        )
    fpr, tpr, _ = roc_curve(y, r)
    precision, recall, _ = precision_recall_curve(y, r)
    return dict(fpr=fpr, tpr=tpr, recall=recall, precision=precision)


def selective_summary(risk_scores, error_labels, min_coverage=0.05):
    """Compute complete discrimination + selective abstention summary for a risk estimator."""
    r, y = validate_risk_labels(risk_scores, error_labels)
    n = len(y)
    n_err = int(round(float(y.sum())))
    base_err = float(y.mean())

    if len(np.unique(y)) < 2 or np.std(r) < 1e-12:
        auroc = 0.5
        auprc = base_err
    else:
        auroc = float(roc_auc_score(y, r))
        auprc = float(average_precision_score(y, r))

    rc = risk_coverage_curve(r, y)
    ora = oracle_risk_coverage(y)
    aurc = float(np.mean(rc["risks"]))
    oracle_aurc = ora["aurc"]
    e_aurc = max(0.0, aurc - oracle_aurc)

    return dict(
        n=n,
        errors=n_err,
        base_error_rate=base_err,
        auroc=auroc,
        auprc=auprc,
        aurc=aurc,
        oracle_aurc=oracle_aurc,
        random_aurc=base_err,
        e_aurc=e_aurc,
        risk_at_90=risk_at_coverage(r, y, 0.90),
        risk_at_80=risk_at_coverage(r, y, 0.80),
        risk_at_70=risk_at_coverage(r, y, 0.70),
        risk_at_50=risk_at_coverage(r, y, 0.50),
        cov_at_10pct_risk=budget_operating_point(r, y, 0.10, min_coverage=min_coverage)["coverage"],
        cov_at_5pct_risk=budget_operating_point(r, y, 0.05, min_coverage=min_coverage)["coverage"],
        cov_at_2pct_risk=budget_operating_point(r, y, 0.02, min_coverage=min_coverage)["coverage"],
        prob_ece=probability_ece(r, y),
    )
