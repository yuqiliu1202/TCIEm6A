from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

FEATURE_DIR = Path(__file__).resolve().parents[1] / "Features"
MATRIX_NAME = "Feature Matrix.csv"
FEATURES = [
    "IRES", "IRES_Count", "IRES_Length", "m6a_in_IRES", "Dist_to_IRES",
    "ORF", "ORF_Count", "ORF_Length", "Dist_to_ORF", "HNRNPC", "YTHDC1",
    "YTHDF1", "YTHDF2", "METTL3", "METTL14", "METTL16", "WTAP", "ALKBH5",
    "FTO", "miRNA", "phastcons", "m6a_in_ORF", "YTHDF3", "RBP_Num",
    "SplicingSite_Num",
]
BASE = {"A": 0, "C": 1, "G": 2, "T": 3, "U": 3, "N": 4}
SPLIT_SEED = 42
MANIFEST_SHA256 = "4e738b9a07896c5e68e208cccf25b00b2d3cae159e61c267cb1147ccef2faba0"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_table(frame, path):
    frame.to_csv(path, sep="\t", index=False, float_format="%.17g",
                 lineterminator="\n", mode="x")


def read_matrix(directory=FEATURE_DIR):
    path = Path(directory) / MATRIX_NAME
    table = pd.read_csv(path)
    required = set(FEATURES) | {"Label", "seq_count"}
    if set(table.columns) != required:
        raise ValueError(f"{path}: missing {sorted(required - set(table.columns))}, "
                         f"unexpected {sorted(set(table.columns) - required)}")
    table = table.rename(columns={"Label": "label"})
    if len(table) != 13934 or table.label.value_counts().to_dict() != {1: 1827, 0: 12107}:
        raise ValueError(f"{path}: expected 1,827 positive and 12,107 negative pairs")
    if not table.seq_count.str.fullmatch(r"[ACGTUNacgtun]{41}", na=False).all():
        raise ValueError(f"{path}: expected 41-nt windows")
    if not np.isfinite(table[FEATURES].to_numpy(dtype=np.float32)).all():
        raise ValueError(f"{path}: missing or nonfinite feature")
    if not table["ORF"].eq(table["ORF_Count"].gt(0).astype(int)).all():
        raise ValueError(f"{path}: ORF must indicate ORF_Count > 0")
    if not table["miRNA"].isin([0, 1]).all():
        raise ValueError(f"{path}: expected binary miRNA")
    table["label"] = table.label.astype(int)
    table["source"] = table.label.map({1: "pos", 0: "neg"})
    table["row_id"] = table.groupby("label", sort=False).cumcount() + 1
    return table


def prepare_data(directory=FEATURE_DIR):
    matrix = read_matrix(directory)
    positives = matrix.loc[matrix.label.eq(1)]
    negatives = matrix.loc[matrix.label.eq(0)].sample(
        n=len(positives), replace=False, random_state=SPLIT_SEED)
    df = pd.concat([positives, negatives], ignore_index=True)
    development, test = train_test_split(
        np.arange(len(df)), test_size=0.2, stratify=df.label, random_state=SPLIT_SEED)
    train, validation = train_test_split(
        development, test_size=0.2, stratify=df.label.iloc[development],
        random_state=SPLIT_SEED)
    indices = {"train": train, "validation": validation, "test": test}
    manifest = df[["source", "row_id", "label"]].copy()
    for split, rows in indices.items():
        manifest.loc[rows, "split"] = split
    serialized = manifest.to_csv(sep="\t", index=False, lineterminator="\n").encode()
    if sha256(serialized).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Split differs from the reference. Check inputs and dependencies.")
    return df, manifest, indices


def tensors(df, device):
    seq = [[BASE.get(c, 5) for c in s.upper()] for s in df.seq_count]
    return (torch.tensor(seq, dtype=torch.long, device=device),
            torch.tensor(df[FEATURES].values, dtype=torch.float32, device=device),
            torch.tensor(df.label.values, dtype=torch.float32, device=device))
