"""Explore attention and word senses on paired prompts."""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from transformers import AutoModel, AutoTokenizer

from .extractor import MODEL


def read_pairs(path):
    groups = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            word = row["word"].strip()
            labels = row["sense_a"], row["sense_b"]
            pair = [row[k].strip() for k in ("prompt_a", "prompt_b")]
            if not word or any(not p.endswith(" " + word) for p in pair):
                raise ValueError(f"End both prompts with a space and {word!r}")
            group = groups.setdefault(word, (labels, []))
            if group[0] != labels or labels[0] == labels[1]:
                raise ValueError(f"Use two consistent sense labels for {word}")
            group[1].extend(pair)
    if not groups or any(len(p) < 6 or len(set(p)) != len(p) for _, p in groups.values()):
        raise ValueError("Provide at least three distinct pairs per word without duplicates")
    return groups


def metrics(a):
    # [layer, head, query, key]. Skip the deterministic first row.
    p = a[:, :, 1:].float()
    bits = -(p * p.clamp_min(1e-12).log2()).sum(-1)
    capacity = torch.arange(2, a.size(-1)+1).log2()
    return torch.stack([p[..., 0].mean(-1), p.diagonal(dim1=-2, dim2=-1).mean(-1),
                        p.diagonal(offset=1, dim1=-2, dim2=-1).mean(-1),
                        bits.mean(-1), (bits / capacity).mean(-1)], -1)


@torch.inference_mode()
def collect(groups, source):
    tok = AutoTokenizer.from_pretrained(source)
    encoded = {}
    for word, (_, prompts) in groups.items():
        ids = tok(prompts, add_special_tokens=False).input_ids
        target = tok(" " + word, add_special_tokens=False).input_ids
        if any(x[-len(target):] != target or not len(target) < len(x) <= 64 for x in ids):
            raise ValueError(f"Check target tokenization and 64-token limit for {word}")
        for a, b in zip(ids[::2], ids[1::2]):
            if len(a) != len(b):
                raise ValueError(f"Match token counts for {tok.decode(a)} and {tok.decode(b)}")
        encoded[word] = ids
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(source, attn_implementation="eager",
                                      dtype=torch.float16 if device == "cuda" else torch.float32
                                      ).eval().to(device)
    cache = {}
    for word, ids in encoded.items():
        print("Extracting", word, flush=True)
        features, heads = [], []
        for start in range(0, len(ids), 8):
            batch = ids[start:start+8]
            lengths = torch.tensor(list(map(len, batch)))
            mask = torch.arange(lengths.max())[None, :] < lengths[:, None]
            tokens = torch.nn.utils.rnn.pad_sequence(list(map(torch.tensor, batch)), batch_first=True)
            out = model(input_ids=tokens.to(device), attention_mask=mask.long().to(device),
                        output_hidden_states=True, output_attentions=True, use_cache=False)
            attention = torch.stack(out.attentions).cpu()
            for j, n in enumerate(lengths.tolist()):
                features.append(torch.stack([h[j, n-1] for h in out.hidden_states]).float().cpu())
                heads.append(metrics(attention[:, j, :, :n, :n]))
        cache[word] = (torch.stack(features), torch.stack(heads))
    return cache

@threadpool_limits.wrap(limits=1, user_api='blas')
def compare(x):
    # Compare across templates only, with identical pair weights for both conditions.
    from sklearn.linear_model import LogisticRegression
    penalty = {'alpha': 0.1} if 'alpha' in LogisticRegression().get_params() else {'C': 10}
    y = np.arange(len(x)) % 2
    folds = np.arange(len(x)) // 2
    i, j = np.triu_indices(len(x), 1)
    across = folds[i] != folds[j]
    same = y[i] == y[j]
    unit = torch.nn.functional.normalize(x.float(), dim=-1).numpy()
    rows = []
    for depth, vectors in enumerate(unit.transpose(1, 0, 2)):
        scores = (vectors @ vectors.T)[i, j]
        within = scores[across & same].mean()
        between = scores[across & ~same].mean()
        pred = np.empty_like(y)
        for fold in np.unique(folds):
            test = folds == fold
            clf = LogisticRegression(max_iter=500, **penalty)
            clf.fit(vectors[~test], y[~test])
            pred[test] = clf.predict(vectors[test])
        rows.append([depth, within, between, within-between, (pred == y).mean()])
    return np.array(rows)


def table(path, columns, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns.split())
        writer.writerows(rows)

def render(cache, folder):
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    heads = torch.cat([h for _, h in cache.values()]).mean(0).numpy()
    table(folder / "heads.csv", "layer head first previous self bits normalized_entropy",
          ([l+1, h+1, *heads[l,h]] for l,h in np.ndindex(heads.shape[:2])))
    for name, indices, titles in [
        ("01_specialization", [0,1,2], ["First token", "Previous token", "Self"]),
        ("02_entropy", [4], ["Normalized entropy"]) ]:
        fig, axes = plt.subplots(1, len(indices), figsize=(4*len(indices)+1, 6),
                                 squeeze=False, layout="constrained")
        for ax, k, title in zip(axes[0], indices, titles):
            im = ax.imshow(heads[:,:,k], vmin=0, vmax=1, aspect="auto", cmap="viridis")
            ax.set(title=title, xlabel="Head", ylabel="Layer")
            ax.set_xticks(range(heads.shape[1]), range(1, heads.shape[1]+1))
            ax.set_yticks(range(0, len(heads), 3), range(1, len(heads)+1, 3))
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=.7)
        fig.savefig(folder / (name+".png"), dpi=140)
        plt.close(fig)
    results = {w: compare(x) for w,(x,_) in cache.items()}
    table(folder / "senses.csv", "word depth within between gap accuracy",
          ([w,int(d),*v] for w,r in results.items() for d,*v in r))
    for name, k, title in [("03_senses",3,"Cosine similarity within minus between senses"),
                           ("04_probe",4,"Held-out pair accuracy")]:
        fig, ax = plt.subplots(figsize=(9,4), layout="constrained")
        for w,r in results.items():
            ax.plot(r[:,0], r[:,k], label=w, marker=".", alpha=.8)
            print(w, title, "at final depth", round(r[-1,k],4))
        ax.axhline(.5 if k==4 else 0, color="black", ls="--", lw=1)
        if k==4:
            ax.set_ylim(-.05,1.05)
        ax.set(title=title, xlabel="Depth (0 = embedding)")
        ax.legend(ncol=len(results) if len(results)<6 else 4)
        fig.savefig(folder / (name+".png"), dpi=140)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("QWEN_MODEL") or MODEL)
    parser.add_argument("--data", type=Path, default=Path("examples.csv"))
    parser.add_argument("--word")
    parser.add_argument("--output", type=Path, default=Path("results/lab"))
    parser.add_argument("--cache", type=Path, help="Reuse features from a previous run")
    args = parser.parse_args()
    groups = read_pairs(args.data)
    if args.word:
        if args.word not in groups:
            parser.error("Choose from " + ", ".join(groups))
        groups = {args.word: groups[args.word]}
    if args.cache:
        saved, cache = torch.load(args.cache, weights_only=True, map_location="cpu")
        if any(saved.get(w) != pair for w,pair in groups.items()):
            parser.error("Data changed. Rerun without --cache.")
        cache = {w: cache[w] for w in groups}
    else:
        cache = collect(groups, args.model)
        args.output.mkdir(parents=True, exist_ok=True)
        torch.save((groups, cache), args.output / "features.pt")
    render(cache, args.output)


if __name__ == "__main__":
    main()
