import numpy as np
import pytest

from src.models import (
    evaluate_combiners_over_splits,
    evaluate_layerwise_probes,
    make_loto_splits,
    make_stratified_splits,
    oof_platt_risk,
)
from src.selective import selective_summary


def _make_synthetic_dataset(n=150, d_depths=5, h_dim=48, seed=123):
    rng = np.random.default_rng(seed)
    tiers = ["tier1_easy", "tier2_medium", "tier3_hard_fact", "tier4_hard_math", "tier5_trap"]
    z_lat = rng.normal(-1.1, 2.5, size=n)
    p_err = 1.0 / (1.0 + np.exp(-z_lat))
    y_err = rng.binomial(1, p_err).astype(int)

    # Depth 0: identical static prompt token embedding (0.50 AUROC!), depths 1..4 increasingly informative
    base_tok = rng.normal(0.0, 1.0, size=(1, h_dim)).astype(np.float32)
    direction = rng.normal(0.0, 1.0, size=(1, h_dim)).astype(np.float32)
    direction /= np.linalg.norm(direction)

    prompt_cube = np.empty((n, d_depths, h_dim), dtype=np.float32)
    answer_cube = np.empty((n, d_depths, h_dim), dtype=np.float32)
    prompt_cube[:, 0, :] = np.repeat(base_tok, n, axis=0)
    answer_cube[:, 0, :] = rng.normal(0.0, 1.0, size=(n, h_dim)).astype(np.float32)

    realized = (2.0 * y_err - 1.0)
    for d in range(1, d_depths):
        scale_p = 0.25 * d
        scale_a = 0.30 * d
        prompt_cube[:, d, :] = rng.normal(0.0, 0.75, size=(n, h_dim)) + (scale_p * z_lat[:, None]) * direction
        answer_cube[:, d, :] = (
            rng.normal(0.0, 0.55, size=(n, h_dim))
            + ((scale_a * z_lat + 0.45 * d * realized)[:, None]) * direction
        )

    # Complementary scalar features (token_min_prob + multi-sample consensus carry orthogonal signal)
    orth_noise = rng.normal(0.0, 0.7, size=n)
    min_prob = 1.0 / (1.0 + np.exp(1.15 * z_lat + 0.5 * orth_noise - 0.8))
    geom_prob = np.clip(min_prob + 0.08, 0.01, 0.999)
    samp_w = np.clip(1.0 / (1.0 + np.exp(1.0 * z_lat - 0.5 * orth_noise - 0.6)), 0.0, 1.0)

    records = []
    for i in range(n):
        mp = float(min_prob[i])
        gp = float(geom_prob[i])
        sw = float(samp_w[i])
        records.append(dict(
            id=f"s_{i:03d}",
            tier=tiers[i % len(tiers)],
            question=f"Synthetic question {i}?",
            gold="42",
            aliases="",
            response="42" if y_err[i] == 0 else "99",
            correct=int(1 - y_err[i]),
            error=int(y_err[i]),
            full_tokens=int(rng.integers(1, 6)),
            answer_tokens=int(rng.integers(1, 4)),
            prompt_mean_surprisal=float(max(0.2, 2.0 + 0.4 * z_lat[i] + rng.normal(0, 0.5))),
            prompt_max_surprisal=float(max(0.5, 3.5 + 0.5 * z_lat[i] + rng.normal(0, 0.6))),
            prompt_last_entropy=float(max(0.05, 0.8 + 0.35 * z_lat[i] + rng.normal(0, 0.3))),
            answer_min_logprob=float(np.log(mp)),
            answer_mean_logprob=float(np.log(gp)),
            full_sum_logprob=float(2.0 * np.log(gp)),
            token_min_prob=mp,
            token_geom_prob=gp,
            seq_raw_prob=float(gp * gp),
            answer_min_margin=float(np.clip(mp - 0.12, 0.01, 0.99)),
            answer_mean_margin=float(np.clip(gp - 0.08, 0.01, 0.99)),
            answer_max_entropy=float(max(0.01, 1.2 + 0.7 * z_lat[i] + rng.normal(0, 0.4))),
            answer_mean_entropy=float(max(0.01, 0.8 + 0.5 * z_lat[i] + rng.normal(0, 0.3))),
            sample_consistency=float(np.round(sw * 5) / 5.0),
            sample_weighted=sw,
            semantic_entropy=float(max(0.0, (1.0 - sw) * 1.8)),
            verbalized_conf=1.0 if z_lat[i] < 0.8 else 0.0,
        ))
    return records, prompt_cube, answer_cube, y_err


def test_depth0_and_shuffled_controls_vs_deep_probes():
    _, prompt_cube, answer_cube, y_err = _make_synthetic_dataset()
    p_oof = evaluate_layerwise_probes(prompt_cube, y_err, n_splits=5, seed=42)
    a_oof = evaluate_layerwise_probes(answer_cube, y_err, n_splits=5, seed=42)
    shuf_oof = evaluate_layerwise_probes(answer_cube, y_err, n_splits=5, seed=42, shuffle_labels=True)

    # Static depth-0 prompt token carries zero feature signal (only fold-prior ~0.50 AUROC)
    d0_sum = selective_summary(p_oof[0], y_err)
    assert 0.45 <= d0_sum["auroc"] <= 0.55
    assert d0_sum["auprc"] == pytest.approx(d0_sum["base_error_rate"], abs=0.03)
    # Shuffled-label control must hover near chance (well below true deep probe)
    shuf_auc = selective_summary(shuf_oof[-1], y_err)["auroc"]
    deep_p_auc = selective_summary(p_oof[-1], y_err)["auroc"]
    deep_a_auc = selective_summary(a_oof[-1], y_err)["auroc"]
    assert 0.35 <= shuf_auc <= 0.65
    assert deep_p_auc > 0.78
    assert deep_a_auc > deep_p_auc


def test_combiners_and_loto_generalization():
    records, prompt_cube, answer_cube, y_err = _make_synthetic_dataset()
    splits = make_stratified_splits(y_err, n_splits=5, seed=42)
    preds = evaluate_combiners_over_splits(records, prompt_cube, answer_cube, y_err, splits, seed=42)

    s_pre = selective_summary(preds["combiner_pregen"], y_err)
    s_wb = selective_summary(preds["combiner_whitebox_1pass"], y_err)
    s_full = selective_summary(preds["combiner_full_all"], y_err)

    assert s_pre["auroc"] > 0.78
    assert s_wb["auroc"] > s_pre["auroc"]
    assert s_full["auroc"] > 0.85
    assert s_full["risk_at_80"] < s_full["base_error_rate"] * 0.65

    loto_splits = make_loto_splits(records)
    assert len(loto_splits) == 5
    platt_r = oof_platt_risk(np.array([1.0 - r["token_min_prob"] for r in records]), y_err, loto_splits)
    assert np.all((platt_r > 0.0) & (platt_r < 1.0))
