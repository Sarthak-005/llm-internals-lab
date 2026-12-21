"""Reliability binning, ECE/MCE, NLL, and Murphy-Brocker Brier decomposition."""
import numpy as np
from sklearn.metrics import roc_auc_score


def validate_probs_labels(probs, labels):
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.ndim != 1 or y.ndim != 1 or len(p) == 0 or len(p) != len(y):
        raise ValueError(f"Expected non-empty 1D probs and labels of equal length, got {p.shape} vs {y.shape}")
    if not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite probabilities or labels")
    if (p < -1e-6).any() or (p > 1.0 + 1e-6).any():
        raise ValueError(f"Probabilities must lie in [0, 1], got [{p.min()}, {p.max()}]")
    if not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("Labels must be binary {0, 1}")
    return np.clip(p, 0.0, 1.0), y


def equal_width_bins(probs, labels, n_bins=10):
    """Partition [0, 1] into M equal-width reliability bins ([low, high), last bin inclusive of 1.0)."""
    p, y = validate_probs_labels(probs, labels)
    n_total = len(p)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bins = []
    for idx in range(int(n_bins)):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        if idx == int(n_bins) - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            pb, yb = p[mask], y[mask]
            mc = float(pb.mean())
            acc = float(yb.mean())
            gap = mc - acc
            # Within-bin Brier residual (Brocker 2009): E[(p - mc)^2 - 2(p - mc)(y - acc)]
            wb = float(np.sum((pb - mc) ** 2 - 2.0 * (pb - mc) * (yb - acc)))
        else:
            mc, acc, gap, wb = float("nan"), float("nan"), float("nan"), 0.0
        bins.append(dict(
            bin_idx=idx,
            low=lo,
            high=hi,
            center=0.5 * (lo + hi),
            count=cnt,
            weight=cnt / n_total,
            mean_conf=mc,
            accuracy=acc,
            gap=gap,
            abs_gap=abs(gap) if cnt > 0 else 0.0,
            within_bin_sum=wb,
        ))
    return bins


def adaptive_bins(probs, labels, n_bins=10):
    """Partition predictions into up to M tie-preserving equal-mass (quantile) reliability bins.

    Tied predictions (e.g., discrete consensus k/K or verbalized percentages) are kept intact in the
    same bin via their cumulative midpoint rank so adaptive ECE is strictly permutation-invariant.
    """
    p, y = validate_probs_labels(probs, labels)
    n_total = len(p)
    m = max(1, min(int(n_bins), n_total))
    u_vals, inv = np.unique(p, return_inverse=True)

    bucket_idxs = {}
    cum = 0
    for u_idx in range(len(u_vals)):
        idxs = np.flatnonzero(inv == u_idx)
        mid_rank = cum + 0.5 * len(idxs)
        b_id = min(m - 1, int((mid_rank * m) / n_total))
        bucket_idxs.setdefault(b_id, []).append(idxs)
        cum += len(idxs)

    bins = []
    for out_idx, b_id in enumerate(sorted(bucket_idxs)):
        idxs = np.concatenate(bucket_idxs[b_id])
        cnt = int(len(idxs))
        pb, yb = p[idxs], y[idxs]
        mc = float(pb.mean())
        acc = float(yb.mean())
        gap = mc - acc
        bins.append(dict(
            bin_idx=out_idx,
            low=float(pb.min()),
            high=float(pb.max()),
            center=mc,
            count=cnt,
            weight=cnt / n_total,
            mean_conf=mc,
            accuracy=acc,
            gap=gap,
            abs_gap=abs(gap),
        ))
    return bins


def brier_decomposition(probs, labels, n_bins=10):
    """Murphy (1973) & Brocker (2009) decomposition: Brier = Reliability - Resolution + Uncertainty + WithinBin."""
    p, y = validate_probs_labels(probs, labels)
    n_total = len(p)
    base_rate = float(y.mean())
    uncertainty = base_rate * (1.0 - base_rate)
    brier = float(np.mean((p - y) ** 2))

    bins = equal_width_bins(p, y, n_bins=n_bins)
    reliability = 0.0
    resolution = 0.0
    within_bin = 0.0
    for b in bins:
        if b["count"] > 0:
            w = b["weight"]
            reliability += w * ((b["mean_conf"] - b["accuracy"]) ** 2)
            resolution += w * ((b["accuracy"] - base_rate) ** 2)
            within_bin += b["within_bin_sum"] / n_total

    reconstructed = reliability - resolution + uncertainty + within_bin
    if abs(reconstructed - brier) > 1e-10:
        raise ValueError(f"Brier decomposition mismatch: {reconstructed} vs {brier}")

    return dict(
        brier=brier,
        reliability=float(reliability),
        resolution=float(resolution),
        uncertainty=float(uncertainty),
        within_bin=float(within_bin),
    )


def calibration_summary(probs, labels, n_bins=10, mce_min_count=5, eps=1e-4):
    """Compute ECE, Adaptive ECE, MCE, Brier decomposition, NLL, overconfidence, and AUROC."""
    p, y = validate_probs_labels(probs, labels)
    eq_bins = equal_width_bins(p, y, n_bins=n_bins)
    ad_bins = adaptive_bins(p, y, n_bins=n_bins)

    ece = sum(b["weight"] * b["abs_gap"] for b in eq_bins if b["count"] > 0)
    adaptive_ece = sum(b["weight"] * b["abs_gap"] for b in ad_bins if b["count"] > 0)

    eligible = [b["abs_gap"] for b in eq_bins if b["count"] >= int(mce_min_count)]
    if not eligible:
        eligible = [b["abs_gap"] for b in eq_bins if b["count"] > 0]
    mce = max(eligible) if eligible else 0.0

    decomp = brier_decomposition(p, y, n_bins=n_bins)
    p_clip = np.clip(p, float(eps), 1.0 - float(eps))
    nll = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))

    acc = float(y.mean())
    mean_conf = float(p.mean())
    overconf = mean_conf - acc

    if len(np.unique(y)) < 2 or np.std(p) < 1e-12:
        auroc = 0.5
    else:
        auroc = float(roc_auc_score(y, p))

    return dict(
        n=len(p),
        accuracy=acc,
        mean_conf=mean_conf,
        overconfidence=float(overconf),
        ece=float(ece),
        adaptive_ece=float(adaptive_ece),
        mce=float(mce),
        brier=decomp["brier"],
        reliability=decomp["reliability"],
        resolution=decomp["resolution"],
        uncertainty=decomp["uncertainty"],
        within_bin=decomp["within_bin"],
        nll=nll,
        auroc=auroc,
    )
