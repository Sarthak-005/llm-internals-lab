"""Run token entropy and log-probability experiments on Qwen2.5-1.5B-Instruct."""
import argparse
import csv
import os
import time
from pathlib import Path

import torch

from .decode import MODEL, load_model, trace_batch
from .report import CAT_ORDER, render_all
from .scoring import grade_answer

VALID_CATEGORIES = frozenset(CAT_ORDER)


def read_questions(path):
    items = []
    seen_ids = set()
    fp_groups = {}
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
            if ent and ent.lower() not in question.lower():
                raise ValueError(f"Entity {ent!r} does not appear in question {qid}")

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

            if pid.startswith("fp"):
                fp_groups.setdefault(pid, []).append(item)
            elif pid.startswith("ep"):
                ep_groups.setdefault(pid, []).append(item)

    for pid, grp in fp_groups.items():
        cats = {g["category"] for g in grp}
        golds = {g["gold"] for g in grp}
        if len(grp) != 2 or cats != {"format_terse", "format_verbose"} or len(golds) != 1:
            raise ValueError(f"Format pair {pid} must pair terse and verbose with identical gold")

    for pid, grp in ep_groups.items():
        cats = {g["category"] for g in grp}
        if len(grp) != 2 or cats != {"common_fact", "fabricated"} or any(not g["entity"] for g in grp):
            raise ValueError(f"Entity pair {pid} must pair common_fact and fabricated with entities")

    if not items:
        raise ValueError("No questions loaded")
    return items


def collect_traces(items, source, max_new_tokens=32, batch_size=8):
    model, tokenizer = load_model(source)
    # Sort within similar lengths only during inference, then restore original order
    order = sorted(range(len(items)), key=lambda i: (items[i]["category"], len(items[i]["question"])))
    traces_by_idx = {}
    t0 = time.perf_counter()
    done = 0
    for start in range(0, len(order), batch_size):
        chunk_idxs = order[start : start + batch_size]
        chunk_items = [items[i] for i in chunk_idxs]
        chunk_traces = trace_batch(model, tokenizer, chunk_items, max_new_tokens=max_new_tokens)
        for i, tr in zip(chunk_idxs, chunk_traces):
            traces_by_idx[i] = tr
        done += len(chunk_idxs)
        elapsed = time.perf_counter() - t0
        rate = done / max(elapsed, 1e-6)
        last = chunk_traces[-1]
        print(
            f"[{done:3d}/{len(items)}] {last['id']} ({last['category']}) "
            f"correct={last['correct']} tokens={last['summary_full']['token_count']} "
            f"ans_min_p={last['summary_answer']['min_prob']:.3f} ({rate:.2f} q/s)",
            flush=True,
        )
    return [traces_by_idx[i] for i in range(len(items))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("QWEN_MODEL") or MODEL)
    parser.add_argument("--data", type=Path, default=Path("questions.csv"))
    parser.add_argument("--category", choices=sorted(VALID_CATEGORIES))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("results/lab215"))
    parser.add_argument("--cache", type=Path, help="Reuse saved traces from scores.pt")
    args = parser.parse_args()

    items = read_questions(args.data)
    if args.category:
        items = [it for it in items if it["category"] == args.category]
    if args.limit:
        items = items[: args.limit]

    if args.cache:
        saved_items, traces = torch.load(args.cache, weights_only=False, map_location="cpu")
        by_id = {it["id"]: (it, tr) for it, tr in zip(saved_items, traces)}
        if any(it["id"] not in by_id or by_id[it["id"]][0] != it for it in items):
            parser.error("Questions changed since cache was saved. Rerun without --cache.")
        traces = []
        for it in items:
            tr = by_id[it["id"]][1]
            aliases = [a.strip() for a in it.get("aliases", "").split("|") if a.strip()]
            tr["correct"] = int(
                bool(grade_answer(tr["response"], it["gold"], aliases=aliases, category=it["category"]))
            )
            traces.append(tr)
        if args.cache.resolve() == (args.output / "scores.pt").resolve():
            torch.save((items, traces), args.output / "scores.pt")
    else:
        traces = collect_traces(items, args.model, max_new_tokens=args.max_new_tokens)
        args.output.mkdir(parents=True, exist_ok=True)
        torch.save((items, traces), args.output / "scores.pt")

    render_all(traces, args.output)
    total = len(traces)
    corr = sum(t["correct"] for t in traces)
    max_diff = max(t["agreement"]["max_logprob_diff"] for t in traces)
    max_tail = max(t["max_tail_mass"] for t in traces)
    print(
        f"Saved {total} traces to {args.output} | overall correct={corr}/{total} "
        f"({corr / total:.2%}) | max two-pass diff={max_diff:.2e} | max padded-tail mass={max_tail:.2e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
