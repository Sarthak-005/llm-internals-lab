"""Layerwise hidden-state error probes, negative controls, and leak-free multi-signal combiners."""
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def unit_normalize(vectors):
    """L2-normalize representation rows so every layer depth sits on the unit hypersphere."""
    x = np.asarray(vectors, dtype=np.float64)
    norms = np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    return x / norms


def _safe_logit(p, eps=1e-5):
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


_HAS_ALPHA_PARAM = "alpha" in LogisticRegression().get_params()


def _make_l2_logistic(c_val):
    reg_kw = {"alpha": 1.0 / max(float(c_val), 1e-6)} if _HAS_ALPHA_PARAM else {"C": float(c_val)}
    return LogisticRegression(solver="lbfgs", max_iter=1000, **reg_kw)


def _fit_predict_ridge_logistic(x_train, y_train, x_test, c_val=1.0):
    """Fit L2-regularized binary logistic regression with single-threaded BLAS and return test probabilities."""
    y_tr = np.asarray(y_train, dtype=int)
    if len(np.unique(y_tr)) < 2 or np.all(np.std(x_train, axis=0) < 1e-12):
        base = float(np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4))
        return np.full(len(x_test), base, dtype=np.float64)

    with threadpool_limits(limits=1, user_api="blas"):
        clf = _make_l2_logistic(c_val)
        clf.fit(x_train, y_tr)
        return clf.predict_proba(x_test)[:, 1].astype(np.float64)


def _select_c_inner_cv(x_train, y_train, c_grid=(0.08, 0.25, 1.0, 3.0), seed=42):
    """Choose L2 inverse-regularization C strictly inside the outer training fold via stratified log-loss."""
    y_tr = np.asarray(y_train, dtype=int)
    n_pos = int(y_tr.sum())
    n_neg = len(y_tr) - n_pos
    if min(n_pos, n_neg) < 4 or np.all(np.std(x_train, axis=0) < 1e-12):
        return 1.0

    n_inner = min(4, min(n_pos, n_neg))
    skf = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    best_c = float(c_grid[0])
    best_loss = float("inf")
    for c_val in c_grid:
        oof = np.empty(len(y_tr), dtype=np.float64)
        for tr_i, va_i in skf.split(x_train, y_tr):
            oof[va_i] = _fit_predict_ridge_logistic(x_train[tr_i], y_tr[tr_i], x_train[va_i], c_val=c_val)
        loss = float(log_loss(y_tr, np.clip(oof, 1e-5, 1.0 - 1e-5), labels=[0, 1]))
        if loss < best_loss:
            best_loss = loss
            best_c = float(c_val)
    return best_c


def evaluate_layerwise_probes(hidden_cube, error_labels, n_splits=5, c_val=5.0, seed=42, shuffle_labels=False):
    """Run out-of-fold L2 linear error probes across all depths D of hidden_cube [N, D, H].

    When shuffle_labels=True, permutes y_train strictly inside each fold as an explicit negative control
    verifying zero high-dimensional leakage (expected AUROC ~ 0.50).
    """
    cube = np.asarray(hidden_cube, dtype=np.float32)
    y = np.asarray(error_labels, dtype=int)
    if cube.ndim != 3 or len(cube) != len(y):
        raise ValueError(f"Expected hidden_cube [N, D, H] matching len(y)={len(y)}, got {cube.shape}")

    n_items, n_depths, _ = cube.shape
    oof_probs = np.empty((n_depths, n_items), dtype=np.float64)
    skf = StratifiedKFold(n_splits=int(n_splits), shuffle=True, random_state=int(seed))

    for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(n_items), y)):
        rng = np.random.default_rng(int(seed) * 100 + fold_idx + 7)
        y_tr = rng.permutation(y[tr_idx]) if shuffle_labels else y[tr_idx]
        for depth in range(n_depths):
            u_all = unit_normalize(cube[:, depth, :])
            oof_probs[depth, te_idx] = _fit_predict_ridge_logistic(
                u_all[tr_idx], y_tr, u_all[te_idx], c_val=c_val
            )
    return oof_probs


def _inner_oof_probe_logit(h_train, y_train, h_test, c_val=1.5, seed=42):
    """Produce leak-free inner-CV probe log-odds on train_idx and full-train probe log-odds on test_idx."""
    u_tr = unit_normalize(h_train)
    u_te = unit_normalize(h_test)
    y_tr = np.asarray(y_train, dtype=int)
    n_pos = int(y_tr.sum())
    n_neg = len(y_tr) - n_pos
    n_inner = min(4, min(n_pos, n_neg))

    if n_inner < 2:
        p_tr = _fit_predict_ridge_logistic(u_tr, y_tr, u_tr, c_val=c_val)
    else:
        skf = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
        p_tr = np.empty(len(y_tr), dtype=np.float64)
        for i_tr, i_va in skf.split(u_tr, y_tr):
            p_tr[i_va] = _fit_predict_ridge_logistic(u_tr[i_tr], y_tr[i_tr], u_tr[i_va], c_val=c_val)

    p_te = _fit_predict_ridge_logistic(u_tr, y_tr, u_te, c_val=c_val)
    return _safe_logit(p_tr), _safe_logit(p_te)


def build_feature_tables(records):
    """Assemble standardized-ready scalar feature columns for the 4 deployment tiers."""
    n = len(records)
    prompt_mean_surp = np.array([r["prompt_mean_surprisal"] for r in records], dtype=np.float64)
    prompt_max_surp = np.array([r["prompt_max_surprisal"] for r in records], dtype=np.float64)
    prompt_last_ent = np.array([r["prompt_last_entropy"] for r in records], dtype=np.float64)

    neg_min_lp = np.array([-r["answer_min_logprob"] for r in records], dtype=np.float64)
    neg_mean_lp = np.array([-r["answer_mean_logprob"] for r in records], dtype=np.float64)
    one_minus_min_margin = np.array([1.0 - r["answer_min_margin"] for r in records], dtype=np.float64)
    one_minus_mean_margin = np.array([1.0 - r["answer_mean_margin"] for r in records], dtype=np.float64)
    ans_max_ent = np.array([r["answer_max_entropy"] for r in records], dtype=np.float64)
    ans_mean_ent = np.array([r["answer_mean_entropy"] for r in records], dtype=np.float64)
    log_ans_len = np.log1p(np.array([r["answer_tokens"] for r in records], dtype=np.float64))
    log_full_len = np.log1p(np.array([r["full_tokens"] for r in records], dtype=np.float64))

    samp_disagree = np.array([1.0 - r["sample_consistency"] for r in records], dtype=np.float64)
    samp_w_disagree = np.array([1.0 - r["sample_weighted"] for r in records], dtype=np.float64)
    sem_ent = np.array([r["semantic_entropy"] for r in records], dtype=np.float64)
    verb_doubt = np.array([1.0 - r["verbalized_conf"] for r in records], dtype=np.float64)

    return dict(
        n=n,
        pregen_scalars=np.column_stack([prompt_mean_surp, prompt_max_surp, prompt_last_ent]),
        whitebox_scalars=np.column_stack([
            neg_min_lp,
            neg_mean_lp,
            one_minus_min_margin,
            one_minus_mean_margin,
            ans_max_ent,
            ans_mean_ent,
            prompt_mean_surp,
            prompt_last_ent,
            log_ans_len,
        ]),
        blackbox_scalars=np.column_stack([
            samp_disagree,
            samp_w_disagree,
            sem_ent,
            verb_doubt,
            log_full_len,
        ]),
        consensus_only=np.column_stack([
            samp_disagree,
            samp_w_disagree,
            sem_ent,
            verb_doubt,
        ]),
    )


def _pooled_late_hidden(hidden_cube, depths=(24, 26, 27, 28)):
    """Average unit-normalized late-layer vectors for stable out-of-fold hidden-state stacking."""
    cube = np.asarray(hidden_cube, dtype=np.float32)
    valid = [d for d in depths if d < cube.shape[1]]
    if not valid:
        valid = [cube.shape[1] - 1]
    normed = [unit_normalize(cube[:, d, :]) for d in valid]
    return unit_normalize(np.mean(normed, axis=0))


def evaluate_combiners_over_splits(records, prompt_cube, answer_cube, error_labels, splits, seed=42):
    """Evaluate all 4 deployment-tier combiners + late-layer probes strictly out-of-sample across `splits`."""
    y = np.asarray(error_labels, dtype=int)
    n = len(y)
    feats = build_feature_tables(records)
    h_prompt_late = _pooled_late_hidden(prompt_cube)
    h_answer_late = _pooled_late_hidden(answer_cube)

    preds = {
        "probe_prompt_late": np.empty(n, dtype=np.float64),
        "probe_answer_late": np.empty(n, dtype=np.float64),
        "combiner_pregen": np.empty(n, dtype=np.float64),
        "combiner_whitebox_1pass": np.empty(n, dtype=np.float64),
        "combiner_blackbox_multi": np.empty(n, dtype=np.float64),
        "combiner_full_all": np.empty(n, dtype=np.float64),
    }

    for fold_idx, (tr_idx, te_idx) in enumerate(splits):
        fold_seed = int(seed) + fold_idx * 13
        y_tr = y[tr_idx]

        # 1. Pure late-layer hidden probes (inner-CV C over unit-sphere norms)
        c_p = _select_c_inner_cv(h_prompt_late[tr_idx], y_tr, c_grid=(0.5, 2.0, 8.0), seed=fold_seed)
        c_a = _select_c_inner_cv(h_answer_late[tr_idx], y_tr, c_grid=(0.5, 2.0, 8.0), seed=fold_seed + 1)

        preds["probe_prompt_late"][te_idx] = _fit_predict_ridge_logistic(
            h_prompt_late[tr_idx], y_tr, h_prompt_late[te_idx], c_val=c_p
        )
        preds["probe_answer_late"][te_idx] = _fit_predict_ridge_logistic(
            h_answer_late[tr_idx], y_tr, h_answer_late[te_idx], c_val=c_a
        )

        # Inner-OOF probe logits for leak-free stacking
        zp_tr, zp_te = _inner_oof_probe_logit(
            h_prompt_late[tr_idx], y_tr, h_prompt_late[te_idx], c_val=c_p, seed=fold_seed
        )
        za_tr, za_te = _inner_oof_probe_logit(
            h_answer_late[tr_idx], y_tr, h_answer_late[te_idx], c_val=c_a, seed=fold_seed + 1
        )

        # Assemble raw matrices per deployment tier
        tier_matrices = {
            "combiner_pregen": (
                np.column_stack([zp_tr, feats["pregen_scalars"][tr_idx]]),
                np.column_stack([zp_te, feats["pregen_scalars"][te_idx]]),
            ),
            "combiner_whitebox_1pass": (
                np.column_stack([zp_tr, za_tr, feats["whitebox_scalars"][tr_idx]]),
                np.column_stack([zp_te, za_te, feats["whitebox_scalars"][te_idx]]),
            ),
            "combiner_blackbox_multi": (
                feats["blackbox_scalars"][tr_idx],
                feats["blackbox_scalars"][te_idx],
            ),
            "combiner_full_all": (
                np.column_stack([zp_tr, za_tr, feats["whitebox_scalars"][tr_idx], feats["consensus_only"][tr_idx]]),
                np.column_stack([zp_te, za_te, feats["whitebox_scalars"][te_idx], feats["consensus_only"][te_idx]]),
            ),
        }

        for key, (x_tr_raw, x_te_raw) in tier_matrices.items():
            scaler = StandardScaler()
            x_tr = scaler.fit_transform(x_tr_raw)
            x_te = scaler.transform(x_te_raw)
            c_best = _select_c_inner_cv(x_tr, y_tr, seed=fold_seed + 3)
            preds[key][te_idx] = _fit_predict_ridge_logistic(x_tr, y_tr, x_te, c_val=c_best)

    return preds


def make_stratified_splits(error_labels, n_splits=5, seed=42):
    y = np.asarray(error_labels, dtype=int)
    skf = StratifiedKFold(n_splits=int(n_splits), shuffle=True, random_state=int(seed))
    return [(tr, te) for tr, te in skf.split(np.zeros(len(y)), y)]


def make_loto_splits(records):
    """Leave-One-Tier-Out (LOTO) splits testing zero-shot transfer across unseen difficulty tiers."""
    tiers = [r["tier"] for r in records]
    unique_tiers = []
    for t in tiers:
        if t not in unique_tiers:
            unique_tiers.append(t)
    splits = []
    for held_out in unique_tiers:
        te = np.array([i for i, t in enumerate(tiers) if t == held_out], dtype=int)
        tr = np.array([i for i, t in enumerate(tiers) if t != held_out], dtype=int)
        if len(te) > 0 and len(tr) > 0:
            splits.append((tr, te))
    return splits


def oof_platt_risk(raw_risk_probs, error_labels, splits):
    """Fit 2-parameter monotonic Platt scaling (a >= 0) on raw risk in [0, 1] across `splits`."""
    r = np.clip(np.asarray(raw_risk_probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    z = _safe_logit(r)
    y = np.asarray(error_labels, dtype=np.float64)
    out = np.empty(len(y), dtype=np.float64)

    for tr_idx, te_idx in splits:
        z_tr, y_tr = z[tr_idx], y[tr_idx]
        if len(np.unique(y_tr)) < 2:
            out[te_idx] = float(np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4))
            continue

        def _obj(params):
            a, b = params
            eta = np.clip(a * z_tr + b, -30.0, 30.0)
            # Stable binary cross-entropy + tiny L2 prior
            nll = np.mean(np.logaddexp(0.0, eta) - y_tr * eta)
            return float(nll + 1e-4 * ((a - 1.0) ** 2 + b * b))

        res = minimize(_obj, x0=np.array([1.0, 0.0]), method="L-BFGS-B", bounds=[(0.0, 20.0), (-20.0, 20.0)])
        a_hat, b_hat = res.x
        eta_te = np.clip(a_hat * z[te_idx] + b_hat, -30.0, 30.0)
        out[te_idx] = 1.0 / (1.0 + np.exp(-eta_te))

    return out

