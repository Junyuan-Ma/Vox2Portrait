import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

try:
    from .dataset import write_manifest
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from diffusion.dataset import write_manifest


def split_by_identity(df, train_ratio=0.8, val_ratio=0.1, seed=0):
    identities = df["identity_id"].drop_duplicates().tolist()
    rng = np.random.default_rng(seed)
    rng.shuffle(identities)
    n = len(identities)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train_ids = set(identities[:n_train])
    val_ids = set(identities[n_train : n_train + n_val])
    test_ids = set(identities[n_train + n_val :])
    return train_ids, val_ids, test_ids


def attach_split(df, train_ratio=0.8, val_ratio=0.1, seed=0):
    train_ids, val_ids, test_ids = split_by_identity(df, train_ratio, val_ratio, seed)
    split = []
    for identity_id in df["identity_id"].tolist():
        if identity_id in train_ids:
            split.append("train")
        elif identity_id in val_ids:
            split.append("val")
        else:
            split.append("test")
    out = df.copy()
    out["split"] = split
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input CSV manifest with at least identity_id, audio_path, frame_path.")
    parser.add_argument("--output", required=True, help="Output manifest CSV path.")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-samples-per-id", type=int, default=0)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if "identity_id" not in df.columns:
        raise KeyError("input manifest must contain identity_id")
    if args.max_samples_per_id and args.max_samples_per_id > 0:
        df = df.groupby("identity_id", group_keys=False).head(args.max_samples_per_id).reset_index(drop=True)
    df = attach_split(df, train_ratio=args.train_ratio, val_ratio=args.val_ratio, seed=args.seed)
    rows = df.to_dict(orient="records")
    write_manifest(rows, args.output)


if __name__ == "__main__":
    main()
