"""Extract one small, aligned batch of raw prompts."""
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
CONTEXTS = ("river", "savings", "stream")
PROMPTS = [f"They walked toward the {word} bank" for word in CONTEXTS]


def validate(attention, states, batch, length):
    if attention.shape != (28, batch, 12, length, length):
        raise ValueError(f"Unexpected attention shape {attention.shape}")
    if states.shape != (29, batch, length, 1536):
        raise ValueError(f"Unexpected hidden state shape {states.shape}")
    if not states.isfinite().all() or not attention.isfinite().all():
        raise ValueError("Nonfinite tensor")
    if attention.triu(1).count_nonzero() or attention.min() < 0:
        raise ValueError("Invalid causal probabilities")
    if (attention.sum(-1) - 1).abs().max() > 0.005:
        raise ValueError("Attention rows must sum to one")


@torch.inference_mode()
def extract(model_path=None):
    source = model_path or os.getenv("QWEN_MODEL") or MODEL
    tokenizer = AutoTokenizer.from_pretrained(source)
    rows = tokenizer(PROMPTS, add_special_tokens=False)["input_ids"]
    if len(set(map(len, rows))) != 1 or len(rows[0]) > 64:
        raise ValueError("Use aligned prompts up to 64 tokens")
    ids = torch.tensor(rows)
    if any(tokenizer.decode(row[-1:]) != " bank" for row in rows) or (
        ids[:, -1].unique().numel() != 1 or not (ids[:, :-2] == ids[0, :-2]).all()
    ):
        raise ValueError("Expected aligned bank tokens and identical prefixes")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        source, attn_implementation="eager",
        dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device).eval()
    out = model(input_ids=ids.to(device), attention_mask=torch.ones_like(ids).to(device),
                output_attentions=True, output_hidden_states=True, use_cache=False)
    attention = torch.stack(out.attentions).float().cpu()
    states = torch.stack(out.hidden_states).float().cpu()
    validate(attention, states, *ids.shape)
    labels = [[tokenizer.decode([i]).strip() for i in row] for row in rows]
    return dict(ids=ids, labels=labels, attention=attention, states=states)


def similarities(states):
    bank = states[:, :, -1]
    return torch.nn.functional.cosine_similarity(bank[:, :1], bank[:, 1:], dim=-1)
