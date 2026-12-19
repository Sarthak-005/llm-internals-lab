"""Run with python -m src.report."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA

from .extractor import CONTEXTS, extract, similarities

COLORS = ["#14659c", "#c74a23", "#008473"]


def save(fig, path):
    fig.savefig(path, dpi=155, bbox_inches="tight")
    plt.close(fig)


def report(data, folder):
    folder.mkdir(exist_ok=True, parents=True)
    states, attention = data["states"], data["attention"]
    tokens = dict(labels=data["labels"], ids=data["ids"].tolist())
    (folder / "tokens.json").write_text(json.dumps(tokens, indent=2))
    fig, axes = plt.subplots(3, 3, figsize=(12, 11), layout="constrained")
    for row, labels in enumerate(data["labels"]):
        for ax, (layer, head) in zip(axes[row], [(1, 1), (14, 1), (28, 1)]):
            im = ax.imshow(attention[layer-1, row, head-1], vmin=0, vmax=1, cmap="magma")
            ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
            ax.set_yticks(range(len(labels)), labels)
            ax.set_title(f"Layer {layer}   /   Head {head}")
    fig.colorbar(im, ax=axes, shrink=.6, label="Attention probability")
    save(fig, folder / "attention.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(attention[:, 0, :, -1, -2], aspect="auto", cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(12), range(1, 13))
    ax.set_yticks(range(0, 28, 3), range(1, 29, 3))
    ax.set(title="Attention from 'bank' to 'river'", xlabel="Head", ylabel="Layer")
    fig.colorbar(im, ax=ax, label="Probability")
    save(fig, folder / "heads.png")

    scores = similarities(states).numpy()
    np.savetxt(folder / "similarity.csv", np.c_[np.arange(29), scores],
               delimiter=",", header="layer,river_savings,river_stream",
               fmt=["%d", "%.8f", "%.8f"], comments="")
    fig, ax = plt.subplots(figsize=(9, 4))
    for y, name, color in zip(scores.T, CONTEXTS[1:], COLORS[1:]):
        ax.plot(y, "o-", ms=4, color=color, label=f"river vs {name}")
    ax.set(title="How similar are the representations of 'bank'?",
           xlabel="Layer (0 = embedding)", ylabel="Cosine similarity", xlim=(0, 28))
    ax.grid(alpha=.2)
    ax.legend()
    save(fig, folder / "similarity.png")

    layers = [0, 7, 14, 21, 28]
    vectors = torch.nn.functional.normalize(states[layers, :, -1], dim=-1)
    pca = PCA(n_components=2, svd_solver="full")
    xy = pca.fit_transform(vectors.flatten(0, 1).numpy()).reshape(len(layers), 3, 2)
    fig, ax = plt.subplots(figsize=(9, 5))
    for points, name, color in zip(xy.transpose(1, 0, 2), CONTEXTS, COLORS):
        ax.plot(*points.T, "o-", color=color, label=name, alpha=.8)
    for layer, center in zip(layers, xy.mean(axis=1)):
        ax.annotate(f"L{layer}", center, xytext=(0, 12), textcoords="offset points")
    a, b = pca.explained_variance_ratio_
    ax.set(title="The final token 'bank' across five depths",
           xlabel=f"PC1 ({a:.1%} variance)", ylabel=f"PC2 ({b:.1%} variance)")
    ax.legend()
    ax.margins(.14)
    save(fig, folder / "pca.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="Local directory or Hugging Face ID")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    data = extract(args.model)
    report(data, args.output)
    torch.save(data, args.output / "tensors.pt")
    print("Saved figures, tokens, scores and tensors to", args.output)
