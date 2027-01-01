"""Score the frozen checkpoints and report per-seed and mean test performance."""
import argparse
import json
from pathlib import Path

from train_tciem6a import configure, now, predict, write_json
from prepare_data import FEATURE_DIR, MATRIX_NAME, digest, prepare_data, tensors, write_table
from tciem6a import TCIEm6A
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (auc, average_precision_score, confusion_matrix,
                             matthews_corrcoef, precision_recall_curve, roc_auc_score)


def metrics(truth, score):
    if not np.all(np.isfinite(score) & (score >= 0) & (score <= 1)):
        raise ValueError("All test scores must be finite probabilities")
    binary = score >= 0.5
    tn, fp, fn, tp = confusion_matrix(truth, binary, labels=[0, 1]).ravel()
    precision, recall, _ = precision_recall_curve(truth, score)
    return dict(AUROC=roc_auc_score(truth, score), AUPRC=auc(recall, precision),
                AP=average_precision_score(truth, score),
                Accuracy=(tp + tn) / len(truth), MCC=matthews_corrcoef(truth, binary),
                F1=2 * tp / (2 * tp + fp + fn), Precision=tp / max(1, tp + fp),
                Sensitivity=tp / (tp + fn), Specificity=tn / (tn + fp),
                TP=tp, TN=tn, FP=fp, FN=fn)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=FEATURE_DIR, help="Folder containing Feature Matrix.csv")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    run = args.run
    destination = run / "evaluation"
    if destination.exists():
        raise FileExistsError(f"Preserving existing evaluation in {destination}")
    config = json.loads((run / "config.json").read_text())
    frozen = json.loads((run / "selected.json").read_text())["checkpoints"]
    if [entry["seed"] for entry in frozen] != config["seeds"]:
        raise ValueError("Expected a frozen checkpoint for each prespecified seed")
    if config["inputs"] != {MATRIX_NAME: digest(args.features / MATRIX_NAME)}:
        raise ValueError(f"Training input changed: {MATRIX_NAME}")
    for name in ["prepare_data.py", "tciem6a.py", "train_tciem6a.py"]:
        if digest(Path(__file__).with_name(name)) != config["code"][name]:
            raise ValueError(f"Training code changed: {name}")
    device = configure(args.device)
    df, manifest, split = prepare_data(args.features)
    if (digest(run / "manifest.tsv") != config["manifest"]
            or not manifest.equals(pd.read_csv(run / "manifest.tsv", sep="\t"))):
        raise ValueError("Training split changed")
    inputs = tensors(df, device)
    valid, test = [torch.as_tensor(split[s], dtype=torch.long) for s in ("validation", "test")]
    valid_scores, test_scores = [manifest.iloc[i.numpy()].copy() for i in (valid, test)]
    models = []
    for record in frozen:
        seed = record["seed"]
        path = run / "weights" / f"seed_{seed}.pt"
        history = pd.read_csv(run / "history" / f"seed_{seed}.tsv", sep="\t",
                              float_precision="round_trip")
        best = history.loc[history.val_AUROC.idxmax()]
        if (record["sha256"] != digest(path) or record["best_epoch"] != best.epoch
                or best.val_AUROC != record["val_AUROC"]):
            raise ValueError(f"Checkpoint or history mismatch for seed {seed}")
        model = TCIEm6A().to(device)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        p = predict(model, inputs, valid)
        if abs(roc_auc_score(valid_scores.label, p) - record["val_AUROC"]) > 1e-10:
            raise ValueError(f"Validation score changed for seed {seed}. Use the training device and software.")
        valid_scores[f"p{seed}"] = p
        models.append(model)

    results = []
    for record, model in zip(frozen, models):
        seed = record["seed"]
        p = predict(model, inputs, test)
        test_scores[f"p{seed}"] = p
        results.append(dict(seed=seed, best_epoch=record["best_epoch"],
                            val_AUROC=record["val_AUROC"], **metrics(test_scores.label, p)))
    per_seed = pd.DataFrame(results)
    summary = per_seed.loc[:, "AUROC":"Specificity"].agg(["mean", "std"]).T
    summary = summary.rename_axis("metric").reset_index()
    destination.mkdir()
    write_table(valid_scores, destination / "validation_scores.tsv")
    write_table(test_scores, destination / "test_scores.tsv")
    write_table(per_seed, destination / "test_metrics.tsv")
    write_table(summary, destination / "test_summary.tsv")
    write_json(destination / "evaluation.json", dict(
        evaluated=now(), device=str(device), threshold=0.5, AUPRC="trapezoidal",
        AP="average precision", spread="sample SD across seeds on the fixed test set",
        evaluator_sha256=digest(__file__)))
    print(per_seed.to_string(index=False), summary.to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
