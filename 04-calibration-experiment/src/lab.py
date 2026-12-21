"""CLI runner for Lab 04: probability calibration, Brier decomposition, and post-hoc scaling."""
import argparse
import csv
import os
import time
from pathlib import Path

import torch

from .extract import (
    MODEL,
    extract_greedy_with_temp_curves,
    extract_multisample_batch,
    extract_verbalized_batch,
    grade_answer,
    load_model,
)
from .report import TIER_ORDER, render_all

VALID_TIERS = frozenset(TIER_ORDER)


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


def collect_records(
    items,
    source,
    k_samples=5,
    temperature=0.7,
    top_p=0.95,
    max_new_tokens=12,
    batch_size=8,
    sample_batch_size=6,
    checkpoint_path=None,
):
    t_init = time.perf_counter()
    print(f"[Init] Loading {source}...", flush=True)
    model, tokenizer = load_model(source)
    print(f"[Init] Loaded on {next(model.parameters()).device} in {time.perf_counter() - t_init:.1f}s", flush=True)

    state = {}
    if checkpoint_path and Path(checkpoint_path).is_file():
        saved = torch.load(checkpoint_path, weights_only=False, map_location="cpu")
        if [it["id"] for it in saved.get("items", [])] == [it["id"] for it in items] and saved.get("k_samples") == k_samples:
            state = saved
            print(f"[Resume] Loaded checkpoint from {checkpoint_path}", flush=True)

    def _save_ckpt():
        if checkpoint_path:
            Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(state, checkpoint_path)

    state["items"] = items
    state["k_samples"] = k_samples

    order = sorted(range(len(items)), key=lambda i: len(items[i]["question"]))

    # Stage 1: Batched greedy + exact lm_head temperature curves
    if "greedy_list" in state and len(state["greedy_list"]) == len(items):
        greedy_list = state["greedy_list"]
        print(f"[Stage 1/3] Reused {len(greedy_list)} greedy records from checkpoint", flush=True)
    else:
        t0 = time.perf_counter()
        g_by_idx = {}
        done = 0
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            recs = extract_greedy_with_temp_curves(
                model, tokenizer, [items[i] for i in idxs], max_new_tokens=max_new_tokens
            )
            for i, rec in zip(idxs, recs):
                g_by_idx[i] = rec
            done += len(idxs)
            if done == len(idxs) or done % 40 == 0 or done == len(items):
                print(f"[Stage 1/3 Greedy+TGrid {done:3d}/{len(items)}] {time.perf_counter() - t0:.1f}s", flush=True)
        greedy_list = [g_by_idx[i] for i in range(len(items))]
        state["greedy_list"] = greedy_list
        _save_ckpt()
        acc = sum(g["correct"] for g in greedy_list)
        print(f"[Stage 1/3] Greedy done in {time.perf_counter() - t0:.1f}s (acc={acc}/{len(items)} = {acc/len(items):.2%})", flush=True)

    # Stage 2: Batched verbalized self-confidence
    if "verbal_list" in state and len(state["verbal_list"]) == len(items):
        verbal_list = state["verbal_list"]
        print(f"[Stage 2/3] Reused {len(verbal_list)} verbalized scores from checkpoint", flush=True)
    else:
        t1 = time.perf_counter()
        v_by_idx = {}
        done = 0
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            v_recs = extract_verbalized_batch(
                model,
                tokenizer,
                [items[i] for i in idxs],
                [greedy_list[i]["response"] for i in idxs],
            )
            for i, vr in zip(idxs, v_recs):
                v_by_idx[i] = vr
            done += len(idxs)
            if done == len(idxs) or done % 48 == 0 or done == len(items):
                print(f"[Stage 2/3 Verbal {done:3d}/{len(items)}] {time.perf_counter() - t1:.1f}s", flush=True)
        verbal_list = [v_by_idx[i] for i in range(len(items))]
        state["verbal_list"] = verbal_list
        _save_ckpt()

    # Stage 3: Batched K-sample semantic agreement (sample_batch_size x K sequences per GEMM)
    sample_list = list(state.get("sample_list", []))
    start_s = len(sample_list)
    t2 = time.perf_counter()
    for b_start in range(start_s, len(items), sample_batch_size):
        b_end = min(b_start + sample_batch_size, len(items))
        s_recs = extract_multisample_batch(
            model,
            tokenizer,
            items[b_start:b_end],
            [g["response"] for g in greedy_list[b_start:b_end]],
            k_samples=k_samples,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        )
        sample_list.extend(s_recs)
        state["sample_list"] = sample_list
        _save_ckpt()
        done_s = len(sample_list)
        if done_s == b_end and (done_s <= start_s + sample_batch_size or done_s % 24 == 0 or done_s == len(items)):
            elapsed = time.perf_counter() - t2
            rate = (done_s - start_s) / max(elapsed, 1e-6)
            print(f"[Stage 3/3 MultiSample {done_s:3d}/{len(items)}] {elapsed:.1f}s ({rate:.2f} q/s)", flush=True)

    records = _merge_records(items, greedy_list, verbal_list, sample_list)
    state["records"] = records
    _save_ckpt()
    return records


def _merge_records(items, greedy_list, verbal_list, sample_list):
    records = []
    for it, g, v, s in zip(items, greedy_list, verbal_list, sample_list):
        aliases = [a.strip() for a in it.get("aliases", "").split("|") if a.strip()]
        corr = int(bool(grade_answer(g["response"], it["gold"], aliases)))
        records.append(dict(
            id=it["id"],
            tier=it["tier"],
            question=it["question"],
            gold=it["gold"],
            aliases=it["aliases"],
            response=g["response"],
            correct=corr,
            full_tokens=g["full_tokens"],
            answer_tokens=g["answer_tokens"],
            token_geom_prob=g["token_geom_prob"],
            token_min_prob=g["token_min_prob"],
            seq_raw_prob=g["seq_raw_prob"],
            answer_max_entropy=g["answer_max_entropy"],
            temp_curve=g["temp_curve"],
            sample_consistency=s["sample_consistency"],
            sample_weighted=s["sample_weighted"],
            sample_responses=s["sample_responses"],
            verbalized_conf=v["verbalized_conf"],
            verbalized_raw=v["raw_text"],
        ))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("QWEN_MODEL") or MODEL)
    parser.add_argument("--data", type=Path, default=Path("questions.csv"))
    parser.add_argument("--tier", choices=sorted(VALID_TIERS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--output", type=Path, default=Path("results/lab240"))
    parser.add_argument("--cache", type=Path, help="Re-run calibration & plotting from saved calibration.pt")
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
            [payload["greedy_list"][i] for i in idxs],
            [payload["verbal_list"][i] for i in idxs],
            [payload["sample_list"][i] for i in idxs],
        )
        if args.cache.resolve() == (args.output / "calibration.pt").resolve():
            payload["records"] = records
            torch.save(payload, args.output / "calibration.pt")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        records = collect_records(
            items,
            args.model,
            k_samples=args.samples,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            checkpoint_path=args.output / "calibration.pt",
        )

    analysis = render_all(records, args.output)
    n = len(records)
    corr = sum(r["correct"] for r in records)
    t_lm = analysis["diagnostics"]["token_geom_prob"].get("mean_lm_head_temp", 1.0)
    print(
        f"Saved {n} calibration records to {args.output} | accuracy={corr}/{n} ({corr/n:.2%}) | "
        f"mean OOF lm_head T*={t_lm:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
