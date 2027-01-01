"""Plot all seed-specific curves from one completed TCIEm6A evaluation."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve

COLORS = ["#12639D", "#D26622", "#008675", "#924A99", "#9C7D12"]
INK, MUTED = "#17283C", "#4B5F73"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#9EADB8", "axes.linewidth": 0.8,
    "text.color": INK, "axes.labelcolor": INK, "axes.labelpad": 8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 3,
    "ytick.major.size": 3, "pdf.fonttype": 42, "axes.axisbelow": True,
})


def panels(title, note, left, right, seeds):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.85))
    fig.subplots_adjust(left=0.09, right=0.975, top=0.71, bottom=0.205, wspace=0.30)
    fig.text(0.04, 0.91, title, fontsize=18, weight="bold")
    fig.text(0.04, 0.852, note, color=MUTED, fontsize=10)
    for ax, heading in zip(axes, (left, right)):
        ax.set_title(heading, loc="left", fontsize=12, weight="bold", pad=13)
        ax.grid(color="#E4EBF0", lw=0.75)
    handles = [Line2D([], [], color=c, lw=2.2, label=f"Seed {s}")
               for s, c in zip(seeds, COLORS)]
    fig.legend(handles=handles, ncol=len(seeds), loc="lower center",
               bbox_to_anchor=(0.5, 0.016), frameon=False, columnspacing=2.2)
    return fig, axes


def export(fig, folder, name):
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)


def plot_test(evaluation, seeds, folder):
    predictions = pd.read_csv(evaluation / "test_scores.tsv", sep="\t", float_precision="round_trip")
    summary = pd.read_csv(evaluation / "test_summary.tsv", sep="\t", index_col="metric")
    truth = predictions.label
    note = (f"Balanced random split   /   {len(truth):,} test pairs "
            f"({truth.sum()} positive, {(truth == 0).sum()} negative)   /   "
            f"Mean ± SD over {len(seeds)} training seeds")
    fig, (roc, pr) = panels("TCIEm6A test performance", note,
                             "A    Receiver operating characteristic",
                             "B    Precision–recall", seeds)
    baseline = dict(color="#83919F", ls=(0, (4, 3)), lw=1.1)
    roc.plot([0, 1], [0, 1], **baseline)
    pr.axhline(truth.mean(), **baseline)
    roc.text(0.58, 0.51, "Chance", color=MUTED, fontsize=9)
    pr.text(0.035, truth.mean() + 0.035, f"Prevalence {truth.mean():.3f}", color=MUTED, fontsize=9)
    values = {"AUROC": [], "AUPRC": []}
    for seed, color in zip(seeds, COLORS):
        p = predictions[f"p{seed}"]
        fpr, tpr, _ = roc_curve(truth, p)
        precision, recall, _ = precision_recall_curve(truth, p)
        roc.plot(fpr, tpr, color=color, lw=1.35, alpha=0.88)
        pr.plot(recall, precision, color=color, lw=1.35, alpha=0.88)
        values["AUROC"].append(auc(fpr, tpr))
        values["AUPRC"].append(auc(recall, precision))
    for ax, metric in [(roc, "AUROC"), (pr, "AUPRC")]:
        result = summary.loc[metric]
        areas = pd.Series(values[metric])
        if abs(areas.mean() - result["mean"]) > 1e-10 or abs(areas.std() - result["std"]) > 1e-10:
            raise ValueError(f"Inconsistent {metric} in scores and summary")
        ax.set(xlim=(-0.012, 1.012), ylim=(-0.012, 1.022))
        ax.set_xticks([0, .2, .4, .6, .8, 1])
        ax.set_yticks([0, .2, .4, .6, .8, 1])
        ax.text(.95, .095, f"{metric}  {result['mean']:.4f} ± {result['std']:.4f}",
                ha="right", weight="bold", fontsize=11, transform=ax.transAxes)
    roc.set(xlabel="False positive rate", ylabel="True positive rate")
    pr.set(xlabel="Recall", ylabel="Precision")
    export(fig, folder, "test_curves")


def plot_history(run, seeds, folder):
    note = "Fixed training and validation sets   /   Circles mark the first maximum validation AUROC for each seed"
    fig, (loss, valid) = panels("TCIEm6A training history", note,
                               "A    Training loss", "B    Validation performance", seeds)
    for seed, color in zip(seeds, COLORS):
        hist = pd.read_csv(run / "history" / f"seed_{seed}.tsv", sep="\t", float_precision="round_trip")
        best = hist.loc[hist.val_AUROC.idxmax()]
        for ax, column in [(loss, "train_BCE"), (valid, "val_AUROC")]:
            ax.plot(hist.epoch, hist[column], color=color, lw=1.4)
            ax.scatter(best.epoch, best[column], s=54, facecolor=color, edgecolor="white", zorder=4)
            ax.set_xlabel("Epoch")
            ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
            ax.margins(x=0.025, y=0.08)
    loss.set_ylabel("Binary cross-entropy")
    valid.set_ylabel("AUROC")
    export(fig, folder, "training_history")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    run = parser.parse_args().run
    seeds = json.loads((run / "config.json").read_text())["seeds"]
    folder = run / "figures"
    folder.mkdir(exist_ok=True)
    plot_test(run / "evaluation", seeds, folder)
    plot_history(run, seeds, folder)
    print(f"Saved PDF and PNG figures to {folder}")


if __name__ == "__main__":
    main()
