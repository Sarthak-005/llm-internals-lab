"""CLI runner for Lab 05: confidence-based error prediction and selective abstention."""
import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch

from .extract import (
    MODEL,
    extract_multisample_batch,
    extract_verbalized_batch,
    extract_whitebox_batch,
    grade_answer,
    load_model,
    try_load_lab04_consensus,
)
from .report import TIER_ORDER, render_all
from .selective import selective_summary

VALID_TIERS = frozenset(TIER_ORDER)
DEFAULT_LAB04_CACHE = Path("../04-calibration-experiment/results/lab240/calibration.pt")


def read_questions(path):
    items = []
    seen = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"id", "tier", "question", "gold", "aliases"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"CSV must contain columns {sorted(required)}")
        for row in reader:
            qid = row["id"].strip()
            tier = row["tier"].strip()
            q = row["question"].strip()
            gold = row["gold"].strip()
            aliases = row["aliases"].strip()
            if not qid or qid in seen:
                raise ValueError(f"Duplicate or empty id {qid!r}")
            if tier not in VALID_TIERS:
                raise ValueError(f"Unknown tier {tier!r} for {qid}")
            if not q or not gold:
                raise ValueError(f"Missing question or gold for {qid}")
            seen.add(qid)
            items.append(dict(id=qid, tier=tier, question=q, gold=gold, aliases=aliases))
    if not items:
        raise ValueError("No questions loaded")
    return items


def collect_all(
    items,
    source,
    max_new_tokens=12,
    batch_size=8,
    k_samples=5,
    temperature=0.7,
    top_p=0.95,
    sample_batch_size=6,
    lab04_cache=DEFAULT_LAB04_CACHE,
    force_sampling=False,
    checkpoint_path=None,
):
    state = {}
    if checkpoint_path and Path(checkpoint_path).is_file():
        saved = torch.load(checkpoint_path, weights_only=False, map_location="cpu")
        if [it["id"] for it in saved.get("items", [])] == [it["id"] for it in items]:
            state = saved
            print(f"[Resume] Loaded checkpoint from {checkpoint_path}", flush=True)

    def _save():
        if checkpoint_path:
            Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(state, checkpoint_path)

    state["items"] = items
    model = None
    tokenizer = None

    def _ensure_model():
        nonlocal model, tokenizer
        if model is None:
            t_init = time.perf_counter()
            print(f"[Init] Loading {source}...", flush=True)
            model, tokenizer = load_model(source)
            print(f"[Init] Loaded on {next(model.parameters()).device} in {time.perf_counter() - t_init:.1f}s", flush=True)

    order = sorted(range(len(items)), key=lambda i: len(items[i]["question"]))

    # Stage 1: Batched greedy + 29-layer prompt & answer hidden states + prompt surprisal + margins
    if (
        "whitebox_list" in state
        and len(state["whitebox_list"]) == len(items)
        and "prompt_cube" in state
        and "answer_cube" in state
    ):
        wb_list = state["whitebox_list"]
        prompt_cube = state["prompt_cube"]
        answer_cube = state["answer_cube"]
        print(f"[Stage 1/2] Reused {len(wb_list)} white-box 29-layer records from checkpoint", flush=True)
    else:
        _ensure_model()
        t0 = time.perf_counter()
        wb_by_idx = {}
        hp_by_idx = {}
        ha_by_idx = {}
        done = 0
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            recs, hp_b, ha_b = extract_whitebox_batch(
                model, tokenizer, [items[i] for i in idxs], max_new_tokens=max_new_tokens
            )
            for j, orig_i in enumerate(idxs):
                wb_by_idx[orig_i] = recs[j]
                hp_by_idx[orig_i] = hp_b[j]
                ha_by_idx[orig_i] = ha_b[j]
            done += len(idxs)
            if done == len(idxs) or done % 32 == 0 or done == len(items):
                print(f"[Stage 1/2 WhiteBox+29Layers {done:3d}/{len(items)}] {time.perf_counter() - t0:.1f}s", flush=True)

        wb_list = [wb_by_idx[i] for i in range(len(items))]
        prompt_cube = np.stack([hp_by_idx[i] for i in range(len(items))], axis=0)
        answer_cube = np.stack([ha_by_idx[i] for i in range(len(items))], axis=0)
        state["whitebox_list"] = wb_list
        state["prompt_cube"] = prompt_cube
        state["answer_cube"] = answer_cube
        _save()
        errs = sum(w["error"] for w in wb_list)
        print(
            f"[Stage 1/2] White-box extraction complete in {time.perf_counter() - t0:.1f}s "
            f"(errors={errs}/{len(items)} = {errs/len(items):.2%}, cube={prompt_cube.shape})",
            flush=True,
        )

    # Stage 2: Join deterministic Lab 04 K=5 multi-sample & verbalized signals (or run standalone fallback)
    if "consensus_list" in state and len(state["consensus_list"]) == len(items) and not force_sampling:
        consensus_list = state["consensus_list"]
        print(f"[Stage 2/2] Reused {len(consensus_list)} consensus records from checkpoint", flush=True)
    else:
        joined = None if force_sampling else try_load_lab04_consensus(items, lab04_cache)
        if joined is not None:
            consensus_list = joined
            print(f"[Stage 2/2] Joined deterministic K=5 multi-sample & verbalized records from {lab04_cache}", flush=True)
        else:
            _ensure_model()
            print("[Stage 2/2] Running standalone verbalized + K-sample extraction...", flush=True)
            v_by_idx = {}
            for start in range(0, len(order), batch_size):
                idxs = order[start : start + batch_size]
                v_recs = extract_verbalized_batch(
                    model,
                    tokenizer,
                    [items[i] for i in idxs],
                    [wb_list[i]["response"] for i in idxs],
                )
                for orig_i, vr in zip(idxs, v_recs):
                    v_by_idx[orig_i] = vr

            s_list = []
            for b_start in range(0, len(items), sample_batch_size):
                b_end = min(b_start + sample_batch_size, len(items))
                s_recs = extract_multisample_batch(
                    model,
                    tokenizer,
                    items[b_start:b_end],
                    [w["response"] for w in wb_list[b_start:b_end]],
                    k_samples=k_samples,
                    temperature=temperature,
                    top_p=top_p,
                    max_new_tokens=max_new_tokens,
                )
                s_list.extend(s_recs)

            consensus_list = []
            for i in range(len(items)):
                vr = v_by_idx[i]
                sr = s_list[i]
                consensus_list.append(dict(
                    verbalized_conf=vr["verbalized_conf"],
                    verbalized_raw=vr["raw_text"],
                    sample_consistency=sr["sample_consistency"],
                    sample_weighted=sr["sample_weighted"],
                    semantic_entropy=sr["semantic_entropy"],
                    sample_responses=sr["sample_responses"],
                ))
        state["consensus_list"] = consensus_list
        _save()

    records = _merge_records(items, wb_list, consensus_list)
    state["records"] = records
    _save()
    return records, prompt_cube, answer_cube


def _merge_records(items, wb_list, consensus_list):
    records = []
    for it, wb, cs in zip(items, wb_list, consensus_list):
        aliases = [a.strip() for a in it.get("aliases", "").split("|") if a.strip()]
        corr = int(bool(grade_answer(wb["response"], it["gold"], aliases)))
        merged = dict(it)
        merged.update(wb)
        merged.update(cs)
        merged["correct"] = corr
        merged["error"] = 1 - corr
        records.append(merged)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("QWEN_MODEL") or MODEL)
    parser.add_argument("--data", type=Path, default=Path("questions.csv"))
    parser.add_argument("--tier", choices=sorted(VALID_TIERS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--lab04-cache", type=Path, default=DEFAULT_LAB04_CACHE)
    parser.add_argument("--run-sampling", action="store_true", help="Run fresh K-sample & verbalized passes instead of reusing Lab 04 cache")
    parser.add_argument("--output", type=Path, default=Path("results/lab240"))
    parser.add_argument("--cache", type=Path, help="Re-run error prediction & plotting from saved error_features.pt")
    args = parser.parse_args()

    items = read_questions(args.data)
    if args.tier:
        items = [it for it in items if it["tier"] == args.tier]
    if args.limit:
        items = items[: args.limit]

    if args.cache:
        payload = torch.load(args.cache, weights_only=False, map_location="cpu")
        saved_map = {it["id"]: idx for idx, it in enumerate(payload["items"])}
        if any(it["id"] not in saved_map for it in items):
            parser.error("Requested items missing from cache. Rerun without --cache.")
        idxs = [saved_map[it["id"]] for it in items]
        records = _merge_records(
            items,
            [payload["whitebox_list"][i] for i in idxs],
            [payload["consensus_list"][i] for i in idxs],
        )
        prompt_cube = payload["prompt_cube"][idxs]
        answer_cube = payload["answer_cube"][idxs]
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        records, prompt_cube, answer_cube = collect_all(
            items,
            args.model,
            max_new_tokens=args.max_new_tokens,
            k_samples=args.samples,
            lab04_cache=args.lab04_cache,
            force_sampling=args.run_sampling,
            checkpoint_path=args.output / "error_features.pt",
        )

    analysis = render_all(records, prompt_cube, answer_cube, args.output)
    y_err = analysis["y_err"]
    wb_sum = selective_summary(analysis["oof_signals"]["combiner_whitebox_1pass"][2], y_err)
    full_sum = selective_summary(analysis["oof_signals"]["combiner_full_all"][2], y_err)
    print(
        f"Saved {len(records)} records to {args.output} | errors={int(y_err.sum())}/{len(y_err)} ({y_err.mean():.2%}) | "
        f"1-Pass White-Box AUROC={wb_sum['auroc']:.4f} AUPRC={wb_sum['auprc']:.4f} Risk@80%={wb_sum['risk_at_80']:.2%} | "
        f"Full Fusion AUROC={full_sum['auroc']:.4f} AUPRC={full_sum['auprc']:.4f} Risk@80%={full_sum['risk_at_80']:.2%}",
        flush=True,
    )


if __name__ == "__main__":
    main()
