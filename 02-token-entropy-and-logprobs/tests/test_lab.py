import csv
from pathlib import Path

import pytest
import torch

from src.lab import read_questions
from src.report import render_all
from src.scoring import sequence_summary, step_metrics


def test_read_questions_validates_dataset(tmp_path):
    base = Path(__file__).resolve().parents[1] / "questions.csv"
    items = read_questions(base)
    assert len(items) == 215

    bad_entity = tmp_path / "bad_entity.csv"
    bad_entity.write_text(
        "id,category,pair_id,entity,question,gold,aliases\n"
        "x1,common_fact,,Atlantis,What is the capital of France?,Paris,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Entity"):
        read_questions(bad_entity)

    bad_pair = tmp_path / "bad_pair.csv"
    bad_pair.write_text(
        "id,category,pair_id,entity,question,gold,aliases\n"
        "t1,format_terse,fp99,,Capital of Italy?,Rome,\n"
        "v1,format_verbose,fp99,,Capital of Spain?,Madrid,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Format pair"):
        read_questions(bad_pair)


def test_render_all_exports_tables_and_figures(tmp_path):
    def make_trace(qid, cat, pid, ent, correct, logits, pieces, roles):
        ids = torch.argmax(logits, dim=-1)
        m = step_metrics(logits, ids, topk=3, vocab_size=4)
        ent_mask = torch.tensor([r == "prompt" and bool(ent) for r in roles], dtype=torch.bool)
        p_len = sum(r in ("template", "prompt") for r in roles) + 1
        return dict(
            id=qid,
            category=cat,
            pair_id=pid,
            entity=ent,
            question=f"Question for {qid} {ent}?",
            gold="Paris",
            aliases="",
            response="".join(p for p, r in zip(pieces, roles) if r not in ("template", "prompt", "eos")),
            correct=correct,
            hit_eos=1,
            prompt_len=p_len,
            gen_len=len(roles) - (p_len - 1),
            vocab_size=4,
            logit_width=4,
            max_tail_mass=0.0,
            agreement=dict(max_logprob_diff=1e-6, max_entropy_diff=1e-6),
            scored_ids=ids.tolist(),
            scored_pieces=pieces,
            scored_roles=roles,
            entity_mask=ent_mask,
            top_decoded=[["a", "b", "c"] for _ in roles],
            metrics=m,
            summary_full=sequence_summary(m, [r in ("boilerplate", "answer_first", "answer") for r in roles]),
            summary_with_eos=sequence_summary(m, [r not in ("template", "prompt") for r in roles]),
            summary_answer=sequence_summary(m, [r in ("answer_first", "answer") for r in roles]),
            summary_boilerplate=sequence_summary(m, [r == "boilerplate" for r in roles]),
            summary_prompt=sequence_summary(m, [r == "prompt" for r in roles]),
            summary_entity=sequence_summary(m, ent_mask),
        )

    sharp = torch.tensor([[6.0, 0.0, -3.0, -3.0]] * 5)
    flat = torch.tensor([[6.0, 0.0, -3.0, -3.0], [1.0, 0.9, 0.8, -2.0], [5.0, 0.0, -2.0, -2.0], [5.0, 0.0, -2.0, -2.0], [6.0, 0.0, -3.0, -3.0]])
    roles = ["template", "prompt", "boilerplate", "answer_first", "eos"]
    pieces = ["user\n", "France", "It is ", "Paris", "<|im_end|>"]

    traces = [
        make_trace("cf1", "common_fact", "ep01", "France", 1, sharp, pieces, roles),
        make_trace("fb1", "fabricated", "ep01", "Veloria", 0, flat, pieces, roles),
        make_trace("ft1", "format_terse", "fp01", "", 1, sharp, pieces, roles),
        make_trace("fv1", "format_verbose", "fp01", "", 0, flat, pieces, roles),
    ]
    render_all(traces, tmp_path)

    for expected in (
        "tokens.csv", "sequences.csv", "roles.csv", "categories.csv",
        "format_pairs.csv", "entity_pairs.csv", "auroc.csv",
        "01_token_anatomy.png", "02_doubt_by_role.png",
        "03_length_and_boilerplate.png", "04_prompt_surprisal.png",
        "05_error_discrimination.png",
    ):
        assert (tmp_path / expected).is_file(), f"Missing {expected}"

    with (tmp_path / "sequences.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
