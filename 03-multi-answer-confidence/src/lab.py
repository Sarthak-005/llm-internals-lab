"""CLI runner for Lab 03: multi-answer sampling, semantic clustering, and verbalized confidence."""
import argparse
import csv
import os
import time
from pathlib import Path

import torch

from .clustering import grade_answer
from .report import CAT_ORDER, render_all
from .sample import (
    MODEL,
    load_model,
    run_greedy_batch,
    run_verbalized_batch,
    sample_questions_batch,
    summarize_question_trace,
)

VALID_CATEGORIES = frozenset(CAT_ORDER)


def read_questions(path):
    items = []
    seen_ids = set()
    ep_groups = {}

    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"id", "category", "pair_id", "entity", "question", "gold", "aliases"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"CSV must contain columns {sorted(required)}")

        for row in reader:
            qid = row["id"].strip()
            cat = row["category"].strip()
            pid = row["pair_id"].strip()
            ent = row["entity"].strip()
            question = row["question"].strip()
            gold = row["gold"].strip()
            aliases = row["aliases"].strip()

            if not qid or qid in seen_ids:
                raise ValueError(f"Duplicate or empty question id {qid!r}")
            if cat not in VALID_CATEGORIES:
                raise ValueError(f"Unknown category {cat!r} for {qid}")
            if not question or not gold:
                raise ValueError(f"Missing question or gold answer for {qid}")

            seen_ids.add(qid)
            item = dict(
                id=qid,
                category=cat,
                pair_id=pid,
                entity=ent,
                question=question,
                gold=gold,
                aliases=aliases,
            )
            items.append(item)
            if pid.startswith("ep"):
                ep_groups.setdefault(pid, []).append(item)

    for pid, grp in ep_groups.items():
        cats = {g["category"] for g in grp}
        if len(grp) != 2 or cats != {"common_fact", "fabricated"}:
            raise ValueError(f"Entity pair {pid} must pair common_fact and fabricated")

    if not items:
        raise ValueError("No questions loaded")
    return items


def select_temp_slice(items, per_cat=5):
    """Deterministic stratified slice across categories for temperature sensitivity check."""
    chosen = []
    for cat in CAT_ORDER:
        sub = [it for it in items if it["category"] == cat]
        chosen.extend(sub[:per_cat])
    return chosen


def collect_all(
    items,
    source,
    k_samples=8,
    temperature=0.7,
    top_p=0.95,
    max_new_tokens=24,
    batch_size=8,
    run_temp_sweep=True,
    checkpoint_path=None,
):
    t_load = time.perf_counter()
    print(f"[Init] Loading {source}...", flush=True)
    model, tokenizer = load_model(source)
    print(f"[Init] Model loaded on {next(model.parameters()).device} in {time.perf_counter() - t_load:.1f}s", flush=True)

    state = {}
    if checkpoint_path and Path(checkpoint_path).is_file():
        saved = torch.load(checkpoint_path, weights_only=False, map_location="cpu")
        if [it["id"] for it in saved.get("items", [])] == [it["id"] for it in items] and saved.get("k_samples") == k_samples:
            state = saved
            print(f"[Resume] Loaded partial checkpoint from {checkpoint_path}", flush=True)

    def _save_ckpt():
        if checkpoint_path:
            Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(state, checkpoint_path)

    state["items"] = items
    state["k_samples"] = k_samples

    order = sorted(range(len(items)), key=lambda i: (items[i]["category"], len(items[i]["question"])))

    # Stage 1: Batched greedy baseline
    if "greedy_list" in state and len(state["greedy_list"]) == len(items):
        greedy_list = state["greedy_list"]
        print(f"[Stage 1/3] Reused {len(greedy_list)} greedy baselines from checkpoint", flush=True)
    else:
        t0 = time.perf_counter()
        greedy_by_idx = {}
        done = 0
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            recs = run_greedy_batch(model, tokenizer, [items[i] for i in idxs], max_new_tokens=max_new_tokens)
            for i, rec in zip(idxs, recs):
                greedy_by_idx[i] = rec
            done += len(idxs)
            if done == len(idxs) or done % 32 == 0 or done == len(items):
                print(f"[Stage 1/3 Greedy {done:3d}/{len(items)}] {time.perf_counter() - t0:.1f}s", flush=True)
        greedy_list = [greedy_by_idx[i] for i in range(len(items))]
        state["greedy_list"] = greedy_list
        _save_ckpt()
        print(
            f"[Stage 1/3] Greedy done in {time.perf_counter() - t0:.1f}s "
            f"(acc={sum(g['correct'] for g in greedy_list)}/{len(items)})",
            flush=True,
        )

    # Stage 2: Batched verbalized self-confidence on greedy answers
    if "verbal_list" in state and len(state["verbal_list"]) == len(items):
        verbal_list = state["verbal_list"]
        print(f"[Stage 2/3] Reused {len(verbal_list)} verbalized scores from checkpoint", flush=True)
    else:
        t1 = time.perf_counter()
        verbal_by_idx = {}
        done = 0
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            chunk_items = [items[i] for i in idxs]
            chunk_ans = [greedy_list[i]["response"] for i in idxs]
            v_recs = run_verbalized_batch(model, tokenizer, chunk_items, chunk_ans)
            for i, v_rec in zip(idxs, v_recs):
                verbal_by_idx[i] = v_rec
            done += len(idxs)
            if done == len(idxs) or done % 48 == 0 or done == len(items):
                print(f"[Stage 2/3 Verbal {done:3d}/{len(items)}] {time.perf_counter() - t1:.1f}s", flush=True)
        verbal_list = [verbal_by_idx[i] for i in range(len(items))]
        state["verbal_list"] = verbal_list
        _save_ckpt()

    # Stage 3: Seeded K-sample stochastic generation (batched 4 questions x K samples = 32 sequences)
    traces = list(state.get("traces", []))
    start_q = len(traces)
    q_batch = 4
    t2 = time.perf_counter()
    for b_start in range(start_q, len(items), q_batch):
        b_end = min(b_start + q_batch, len(items))
        chunk_items = items[b_start:b_end]
        batch_samples = sample_questions_batch(
            model,
            tokenizer,
            chunk_items,
            k_samples=k_samples,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        )
        for offset, samples in enumerate(batch_samples):
            idx = b_start + offset
            tr = summarize_question_trace(items[idx], greedy_list[idx], samples, verbal_list[idx])
            traces.append(tr)
        state["traces"] = traces
        _save_ckpt()
        q_num = len(traces)
        elapsed = time.perf_counter() - t2
        rate = (q_num - start_q) / max(elapsed, 1e-6)
        last_tr = traces[-1]
        print(
            f"[Stage 3/3 {q_num:3d}/{len(items)}] {last_tr['id']} ({last_tr['category']}) "
            f"greedy={last_tr['greedy_correct']} maj={last_tr['majority_correct']} "
            f"clusters={last_tr['clustered']['n_semantic_clusters']} "
            f"sc={last_tr['clustered']['self_consistency']:.2f} "
            f"verb={last_tr['verbal']['verbalized_conf']:.2f} ({rate:.2f} q/s)",
            flush=True,
        )

    temp_sweep = dict(state.get("temp_sweep", {}))
    if run_temp_sweep and len(items) >= 12:
        slice_items = select_temp_slice(items, per_cat=3)
        trace_map = {tr["id"]: tr for tr in traces}
        temp_sweep[round(float(temperature), 2)] = [trace_map[it["id"]] for it in slice_items]

        for extra_t in (0.4, 1.0):
            key_t = round(extra_t, 2)
            if abs(extra_t - temperature) < 1e-4 or (key_t in temp_sweep and len(temp_sweep[key_t]) == len(slice_items)):
                continue
            t_sw = time.perf_counter()
            sw_traces = []
            for s_start in range(0, len(slice_items), q_batch):
                s_chunk = slice_items[s_start : s_start + q_batch]
                b_samps = sample_questions_batch(
                    model,
                    tokenizer,
                    s_chunk,
                    k_samples=k_samples,
                    temperature=extra_t,
                    top_p=top_p,
                    max_new_tokens=max_new_tokens,
                )
                for it, s_extra in zip(s_chunk, b_samps):
                    base_tr = trace_map[it["id"]]
                    sw_traces.append(summarize_question_trace(it, base_tr["greedy"], s_extra, base_tr["verbal"]))
            temp_sweep[key_t] = sw_traces
            state["temp_sweep"] = temp_sweep
            _save_ckpt()
            print(
                f"[Temp sweep T={extra_t:.1f}] {len(sw_traces)} questions in {time.perf_counter() - t_sw:.1f}s",
                flush=True,
            )

    state["traces"] = traces
    state["temp_sweep"] = temp_sweep
    _save_ckpt()
    return traces, temp_sweep


def _recompute_from_raw(items, cached_traces, cached_temp_sweep):
    """Re-run deterministic clustering & grading when rendering from cache."""
    by_id = {tr["id"]: tr for tr in cached_traces}
    rebuilt = []
    for it in items:
        old = by_id[it["id"]]
        aliases = [a.strip() for a in it.get("aliases", "").split("|") if a.strip()]
        old["greedy"]["correct"] = int(
            bool(grade_answer(old["greedy"]["response"], it["gold"], aliases, it["category"]))
        )
        for s in old["samples"]:
            s["correct"] = int(
                bool(grade_answer(s["response"], it["gold"], aliases, it["category"]))
            )
        rebuilt.append(summarize_question_trace(it, old["greedy"], old["samples"], old["verbal"]))

    rebuilt_temp = {}
    if cached_temp_sweep:
        it_map = {it["id"]: it for it in items}
        for temp, t_list in cached_temp_sweep.items():
            sub_rebuilt = []
            for old in t_list:
                if old["id"] not in it_map:
                    continue
                it = it_map[old["id"]]
                aliases = [a.strip() for a in it.get("aliases", "").split("|") if a.strip()]
                for s in old["samples"]:
                    s["correct"] = int(
                        bool(grade_answer(s["response"], it["gold"], aliases, it["category"]))
                    )
                sub_rebuilt.append(summarize_question_trace(it, old["greedy"], old["samples"], old["verbal"]))
            if sub_rebuilt:
                rebuilt_temp[temp] = sub_rebuilt
    return rebuilt, rebuilt_temp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("QWEN_MODEL") or MODEL)
    parser.add_argument("--data", type=Path, default=Path("questions.csv"))
    parser.add_argument("--category", choices=sorted(VALID_CATEGORIES))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--no-temp-sweep", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/lab180"))
    parser.add_argument("--cache", type=Path, help="Reuse saved samples.pt without model inference")
    args = parser.parse_args()

    items = read_questions(args.data)
    if args.category:
        items = [it for it in items if it["category"] == args.category]
    if args.limit:
        items = items[: args.limit]

    if args.cache:
        payload = torch.load(args.cache, weights_only=False, map_location="cpu")
        saved_items = payload["items"]
        saved_map = {it["id"]: it for it in saved_items}
        if any(it["id"] not in saved_map or saved_map[it["id"]]["question"] != it["question"] for it in items):
            parser.error("Questions changed since cache was saved. Rerun without --cache.")
        traces, temp_sweep = _recompute_from_raw(items, payload["traces"], payload.get("temp_sweep", {}))
        if args.cache.resolve() == (args.output / "samples.pt").resolve():
            payload["traces"] = traces
            payload["temp_sweep"] = temp_sweep
            torch.save(payload, args.output / "samples.pt")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        ckpt_file = args.output / "samples.pt"
        traces, temp_sweep = collect_all(
            items,
            args.model,
            k_samples=args.samples,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            run_temp_sweep=not args.no_temp_sweep,
            checkpoint_path=ckpt_file,
        )

    render_all(traces, args.output, temp_sweep=temp_sweep)
    n = len(traces)
    g_ok = sum(t["greedy_correct"] for t in traces)
    m_ok = sum(t["majority_correct"] for t in traces)
    wn_ok = sum(t["weighted_norm_correct"] for t in traces)
    print(
        f"Saved {n} traces to {args.output} | greedy={g_ok}/{n} ({g_ok / n:.2%}) | "
        f"majority={m_ok}/{n} ({m_ok / n:.2%}) | weighted_norm={wn_ok}/{n} ({wn_ok / n:.2%})",
        flush=True,
    )


if __name__ == "__main__":
    main()
