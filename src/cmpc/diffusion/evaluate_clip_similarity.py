from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    from .inference_utils import load_clip_backend, load_rgb_image
except ImportError:  # pragma: no cover
    from inference_utils import load_clip_backend, load_rgb_image


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate generated/reference CLIP image similarity.")
    parser.add_argument("--generated_manifest", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--model_name", default="ViT-B/32", help="CLIP model name, e.g. ViT-B/32.")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def choose_device(args):
    if args.cpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device(f"cuda:{args.gpu}")
    return torch.device("cpu")


class GeneratedPairDataset(Dataset):
    def __init__(self, generated_manifest):
        self.df = pd.read_csv(generated_manifest).reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        return {
            "generated_path": str(row["generated_path"]),
            "reference_path": str(row["reference_path"]),
            "identity_id": str(row["identity_id"]),
            "audio_path": str(row.get("audio_path", "")),
            "source_video": str(row.get("source_video", "")),
        }


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def main():
    args = parse_args()
    device = choose_device(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = GeneratedPairDataset(args.generated_manifest)
    if args.max_samples:
        dataset.df = dataset.df.iloc[: args.max_samples].reset_index(drop=True)
    if len(dataset) == 0:
        raise RuntimeError("Generated manifest is empty.")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    model, preprocess, backend = load_clip_backend(args.model_name, device)

    rows = []
    similarities = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="clip", unit="batch"):
            generated_images = [preprocess(load_rgb_image(path)) for path in batch["generated_path"]]
            reference_images = [preprocess(load_rgb_image(path)) for path in batch["reference_path"]]
            generated_tensor = torch.stack(generated_images, dim=0).to(device)
            reference_tensor = torch.stack(reference_images, dim=0).to(device)

            generated_emb = model.encode_image(generated_tensor)
            reference_emb = model.encode_image(reference_tensor)
            # CPU does not implement cosine-similarity kernels for float16.
            generated_emb = F.normalize(generated_emb.float(), dim=1).cpu()
            reference_emb = F.normalize(reference_emb.float(), dim=1).cpu()
            cosine = F.cosine_similarity(generated_emb, reference_emb, dim=1).numpy().tolist()
            similarities.extend(cosine)

            for i, score in enumerate(cosine):
                rows.append(
                    {
                        "index": len(rows),
                        "identity_id": str(batch["identity_id"][i]),
                        "clip_cosine": float(score),
                        "generated_path": str(batch["generated_path"][i]),
                        "reference_path": str(batch["reference_path"][i]),
                        "audio_path": str(batch["audio_path"][i]),
                        "source_video": str(batch["source_video"][i]),
                    }
                )

    metrics_path = output_dir / "clip_similarity_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "index",
                "identity_id",
                "clip_cosine",
                "generated_path",
                "reference_path",
                "audio_path",
                "source_video",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    similarities = np.asarray(similarities, dtype=np.float32)
    summary = {
        "generated_manifest": str(args.generated_manifest),
        "num_pairs": int(similarities.shape[0]),
        "backend": backend,
        "clip_cosine_mean": float(similarities.mean()) if similarities.size else 0.0,
        "clip_cosine_std": float(similarities.std()) if similarities.size else 0.0,
        "clip_cosine_median": float(np.median(similarities)) if similarities.size else 0.0,
        "clip_cosine_min": float(similarities.min()) if similarities.size else 0.0,
        "clip_cosine_max": float(similarities.max()) if similarities.size else 0.0,
    }
    write_json(output_dir / "clip_similarity_summary.json", summary)

    print(f"pairs: {summary['num_pairs']}")
    print(
        "CLIP cosine: mean {:.4f} | std {:.4f} | median {:.4f}".format(
            summary["clip_cosine_mean"],
            summary["clip_cosine_std"],
            summary["clip_cosine_median"],
        )
    )
    print(f"metrics: {metrics_path}")


if __name__ == "__main__":
    main()
