"""Train the full model. The test partition is never scored by this script."""
import argparse
import json
import os
import platform
import random
from datetime import datetime, timezone
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[key] = "2"

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import roc_auc_score

from prepare_data import (FEATURE_DIR, FEATURES, MATRIX_NAME, SPLIT_SEED, digest,
                          prepare_data, tensors, write_table)
from tciem6a import TCIEm6A

SEEDS = (42, 43, 44, 45, 46)
BATCH = 64
LR = 0.001
PATIENCE = 10
MAX_EPOCHS = 100


def now():
    return datetime.now(timezone.utc).isoformat()


def configure(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu for a CPU run.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return torch.device("cuda:0" if name == "cuda" else "cpu")


def write_json(path, data):
    with path.open("x") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)


@torch.no_grad()
def predict(model, inputs, rows):
    model.eval()
    sequence, features, _ = inputs
    scores = [model(sequence[i], features[i]) for i in rows.split(BATCH)]
    return torch.cat(scores).cpu().numpy().astype(float)


def train_seed(seed, inputs, train, valid, run, max_epochs=MAX_EPOCHS):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    sequence, features, labels = inputs
    model = TCIEm6A().to(labels.device)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n != 573372:
        raise RuntimeError(f"Unexpected parameter count {n}")
    print(f"Seed {seed} | {n:,} parameters | {next(model.parameters()).device}")
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3)
    criterion = torch.nn.BCELoss()
    checkpoint = run / "weights" / f"seed_{seed}.pt"
    history = []
    best, chosen = -1.0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        lr = optimizer.param_groups[0]["lr"]
        for rows in train[torch.randperm(len(train))].split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            prob = model(sequence[rows], features[rows])
            loss = criterion(prob, labels[rows])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(rows)
        score = predict(model, inputs, valid)
        auc = float(roc_auc_score(labels[valid].cpu().numpy(), score))
        history.append(dict(seed=seed, epoch=epoch, train_BCE=total_loss / len(train),
                            val_AUROC=auc, lr=lr))
        if auc > best:
            best, chosen = auc, epoch
            torch.save(model.state_dict(), checkpoint)
        scheduler.step(auc)
        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch:3d} | validation AUROC {auc:.6f} | learning rate {lr:g}")
        if epoch - chosen >= PATIENCE:
            break
    write_table(pd.DataFrame(history), run / "history" / f"seed_{seed}.tsv")
    print(f"Selected epoch {chosen} of {epoch} | validation AUROC {best:.6f}", flush=True)
    return dict(seed=seed, best_epoch=chosen, epochs_run=epoch, val_AUROC=best,
                sha256=digest(checkpoint))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=FEATURE_DIR, help="Folder containing Feature Matrix.csv")
    parser.add_argument("--run", type=Path, required=True, help="New output directory")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    args = parser.parse_args()
    if not 1 <= args.max_epochs <= MAX_EPOCHS:
        parser.error(f"--max-epochs must be between 1 and {MAX_EPOCHS}")
    device = configure(args.device)
    df, manifest, split = prepare_data(args.features)
    run = args.run
    run.mkdir(parents=True, exist_ok=False)
    (run / "weights").mkdir()
    (run / "history").mkdir()
    write_table(manifest, run / "manifest.tsv")
    counts = manifest.groupby(["split", "label"]).size().reset_index(name="records")
    write_table(counts, run / "counts.tsv")
    environment = dict(python=platform.python_version(), torch=torch.__version__,
                       numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
                       device=str(device), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    if device.type == "cuda":
        environment.update(gpu=torch.cuda.get_device_name(device),
                           capability=torch.cuda.get_device_capability(device))
    print(now(), environment, counts.to_string(index=False), sep="\n", flush=True)
    config = dict(started=now(), environment=environment, model="TCIEm6A", parameters=573372,
                  features=FEATURES, seeds=SEEDS, split_seed=SPLIT_SEED, batch_size=BATCH,
                  max_epochs=args.max_epochs, loss="BCE", optimizer="Adam", learning_rate=LR,
                  scheduler="ReduceLROnPlateau(max, factor=0.5, patience=3)",
                  selection="earliest maximum validation AUROC", patience=PATIENCE,
                  inputs={MATRIX_NAME: digest(args.features / MATRIX_NAME)},
                  manifest=digest(run / "manifest.tsv"),
                  code={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")})
    write_json(run / "config.json", config)
    inputs = tensors(df, device)
    train, valid = [torch.as_tensor(split[s], dtype=torch.long) for s in ("train", "validation")]
    selected = [train_seed(seed, inputs, train, valid, run, args.max_epochs) for seed in SEEDS]
    write_json(run / "selected.json", dict(frozen=now(), checkpoints=selected))
    print(now(), "All checkpoints frozen. Ready for independent test evaluation.")


if __name__ == "__main__":
    main()
