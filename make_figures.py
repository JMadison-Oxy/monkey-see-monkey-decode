"""
make_figures.py
Draw the paper's three result figures from the saved results.

  results/fig_rdms.pdf      Figure 2: Bert's and Lupo's RDMs side by side
  results/fig_transfer.pdf  Figure 3: original vs strict transfer vs ceiling
  results/fig_dropping.pdf  Figure 4: neuron-dropping curves

Needs the JSON files written by cross_monkey_svm.py, strict_transfer.py and
neuron_dropping.py (both modes). The RDM figure also needs the data (or the
cached results/pop_cross.npz).

Usage:
    python3 make_figures.py --data <csv folder> --out results
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from load_data import load_population
from rdm import build_rdm

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#bbbbbb"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999", "xtick.color": "#666", "ytick.color": "#666",
})


def load_json(out, name):
    with open(os.path.join(out, name)) as f:
        return json.load(f)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"wrote {out}/{name}.pdf")


def fig_rdms(pop, out):
    """Stimuli are ordered by ID, which groups them into 8 blocks of 25 by orientation."""
    block_labels = list(pop["orient"][::25])
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.85))
    for ax, monkey in zip(axes, ("bert", "lupo")):
        im = ax.imshow(build_rdm(pop[monkey]), cmap="viridis", vmin=0, vmax=1.6,
                       interpolation="nearest")
        ax.set_title(f"{monkey.capitalize()} ({pop[monkey].shape[1]} sites)", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks(np.arange(12.5, 200, 25))
        ax.set_yticklabels(block_labels if ax is axes[0] else [], fontsize=5)
        for k in range(1, 8):
            ax.axhline(k * 25 - .5, color="w", lw=.3)
            ax.axvline(k * 25 - .5, color="w", lw=.3)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=axes, fraction=.03, pad=.02)
    cb.ax.tick_params(labelsize=5)
    cb.set_label("1 − Pearson r", fontsize=6)
    save(fig, out, "fig_rdms")


def fig_transfer(out):
    cm = load_json(out, "cross_monkey_results.json")
    st = load_json(out, "strict_transfer_results.json")["strict"]
    # For each direction, the ceiling is the strict within-monkey accuracy of the TEST animal.
    data = {
        task: {
            "Original transfer": [cm["bert_to_lupo"][task]["acc"], cm["lupo_to_bert"][task]["acc"]],
            "Strict transfer": [st["bert_to_lupo"][task], st["lupo_to_bert"][task]],
            "Within-monkey ceiling": [st["within_lupo"][task], st["within_bert"][task]],
        } for task in ("identity", "orientation")}
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True)
    for ax, task, chance, title in [(axes[0], "identity", 1 / 25, "Identity (25-way)"),
                                    (axes[1], "orientation", 1 / 7, "Orientation (7-way)")]:
        x, w = np.arange(2), .26
        for i, (label, color) in enumerate([("Original transfer", BLUE),
                                            ("Strict transfer", ORANGE),
                                            ("Within-monkey ceiling", GRAY)]):
            vals = np.array(data[task][label]) * 100
            bars = ax.bar(x + (i - 1) * w, vals, w * .92, color=color, label=label)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}",
                        ha="center", fontsize=5.5, color="#191919")
        ax.axhline(chance * 100, ls="--", color="#666", lw=.7)
        ax.text(1.45, chance * 100 + 1.5, "chance", fontsize=5, color="#666", ha="right")
        ax.set_xticks(x)
        ax.set_xticklabels(["Bert→Lupo", "Lupo→Bert"])
        ax.set_title(title, fontsize=8)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               fontsize=5.5, frameon=False, bbox_to_anchor=(.5, -.06))
    fig.tight_layout(rect=(0, .07, 1, 1))
    save(fig, out, "fig_transfer")


def fig_dropping(out):
    curves = {"Original": (load_json(out, "neuron_dropping_original.json")["curve"], BLUE),
              "Strict": (load_json(out, "neuron_dropping_strict.json")["curve"], ORANGE)}
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.75), sharey=True)
    for ax, task, chance, title in [(axes[0], "identity", 4, "Identity (25-way)"),
                                    (axes[1], "orientation", 100 / 7, "Orientation (7-way)")]:
        for label, (curve, color) in curves.items():
            ns = sorted(int(k) for k in curve)
            m = np.array([curve[str(n)][task]["mean"] for n in ns]) * 100
            s = np.array([curve[str(n)][task]["sd"] for n in ns]) * 100
            ax.fill_between(ns, m - s, m + s, color=color, alpha=.18, lw=0)
            ax.plot(ns, m, "-o", color=color, ms=2.5, lw=1.2, label=f"{label} (±1 SD)")
        ax.axhline(chance, ls="--", color="#666", lw=.7)
        ax.axvline(59, ls=":", color="#666", lw=.7)
        ax.text(61, 3 if task == "orientation" else 9, "n = 59", fontsize=5, color="#666")
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Bert sites used")
        ax.set_ylim(0, 80)
    axes[0].set_ylabel("Bert→Lupo accuracy (%)")
    axes[0].legend(fontsize=5.5, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, out, "fig_dropping")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with the 193 raster CSVs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    fig_rdms(load_population(a.data, a.out, window="cross"), a.out)
    fig_transfer(a.out)
    fig_dropping(a.out)


if __name__ == "__main__":
    main()
