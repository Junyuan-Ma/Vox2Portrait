"""Build a strictly loaded, ordered and independently verified CMPC face bank.

Four GPUs: distributed.launch --nproc_per_node=4 --use_env ... --phase extract
Then one GPU: ... --phase assemble --num-shards 4. Extraction is resumable.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import yaml

try:
    from .conditioning_protocol import (AUDIO_PREPROCESSING, FACE_PREPROCESSING,
                                        load_cmpc_weights, sha256_file)
    from .dataset import load_image
    from .prototype_bank import _to_cpu, save_face_centroid_bank
except ImportError:
    from conditioning_protocol import (AUDIO_PREPROCESSING, FACE_PREPROCESSING,
                                       load_cmpc_weights, sha256_file)
    from dataset import load_image
    from prototype_bank import _to_cpu, save_face_centroid_bank

ROOT = Path(__file__).resolve().parents[3]
CMPC_ROOT = ROOT / "experiments/cmpc"


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


class FaceRows(Dataset):
    def __init__(self, rows, start, end):
        self.paths = rows["frame_path"].iloc[start:end].astype(str).tolist()
        self.start = start

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        try:
            return load_image(self.paths[index], 224)
        except Exception as exc:
            raise RuntimeError("Bank row {} cannot decode {}: {}".format(
                self.start + index, self.paths[index], exc)) from exc


def resolve_inputs(cfg, checkpoint_override=None):
    import pandas as pd
    data = cfg.get("data", cfg.get("dataset", {}))
    split = data.get("split") or (data.get("train_splits") or ["train"])[0]
    manifest = Path(data["manifest_file"]).expanduser().resolve()
    rows = pd.read_csv(manifest)
    if "split" not in rows:
        raise ValueError("Bank requires an explicit training split column")
    rows = rows[rows["split"] == split].reset_index(drop=True)
    if len(rows) == 0:
        raise ValueError("Empty bank training split: " + split)
    checkpoint = checkpoint_override or cfg.get("cmpc_checkpoint") or cfg.get("model", {}).get("checkpoint_path")
    if not checkpoint:
        raise ValueError("Specify --checkpoint or cmpc_checkpoint; no random-weight fallback")
    checkpoint = Path(checkpoint).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    if checkpoint.is_dir():
        checkpoint = checkpoint / "checkpoint.pth.tar"
    return rows, manifest, split, checkpoint.resolve()


def load_model(cfg, checkpoint):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(CMPC_ROOT))
    from models import __dict__ as registry
    model_cfg = cfg.get("cmpc")
    if model_cfg:
        from importlib import import_module
        module, name = model_cfg["target"].rsplit(".", 1)
        model = getattr(import_module(module), name)(**model_cfg.get("params", {}))
    else:
        model_cfg = cfg["model"]
        model = registry[model_cfg["arch"]](**model_cfg["args"])
    provenance = load_cmpc_weights(model, checkpoint, strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.eval(), provenance


def extraction_protocol(rows, manifest, split, provenance, shards):
    return dict(provenance, schema="cmpc_face_bank_v2", manifest_file=str(manifest),
                manifest_sha256=sha256_file(manifest), split=split, rows=len(rows),
                dimensions=512, shards=shards, audio_preprocessing=AUDIO_PREPROCESSING,
                face_preprocessing=FACE_PREPROCESSING, image_size=224, dtype="float32",
                tf32=False, feature_normalization="L2", row_order="manifest filtered by split, unchanged")


@torch.no_grad()
def extract(model, rows, protocol, cache, rank, shards, device, batch_size, workers):
    start, end = len(rows) * rank // shards, len(rows) * (rank + 1) // shards
    if start == end:
        raise ValueError("More shards than samples")
    cache.mkdir(parents=True, exist_ok=True)
    feature_path = cache / "faces_{:03d}_of_{:03d}.npy".format(rank, shards)
    status_path = feature_path.with_suffix(".json")
    expected = dict(protocol, start=start, end=end, rank=rank)
    completed = 0
    if status_path.exists():
        status = json.loads(status_path.read_text())
        if status["protocol"] != expected:
            raise ValueError("Existing shard has a different checkpoint/manifest/protocol: " + str(status_path))
        completed = int(status["completed"])
        if not 0 <= completed <= end - start:
            raise ValueError("Invalid extraction progress")
        features = np.lib.format.open_memmap(feature_path, mode="r+")
        if features.shape != (end - start, 512) or features.dtype != np.float32:
            raise ValueError("Invalid feature cache shape/dtype")
    else:
        if feature_path.exists():
            raise FileExistsError("Orphan feature cache; use a new cache directory: " + str(feature_path))
        features = np.lib.format.open_memmap(feature_path, mode="w+", dtype=np.float32,
                                              shape=(end - start, 512))
        write_json(status_path, {"protocol": expected, "completed": 0})
    print("rank={} strict checkpoint={} tensors={} cached={}/{}".format(
        rank, protocol["checkpoint_path"], protocol["state_tensors"], completed, end - start), flush=True)
    if completed == end - start:
        return
    model.to(device)
    options = {"multiprocessing_context": "spawn"} if workers else {}
    loader = DataLoader(FaceRows(rows, start + completed, end), batch_size=batch_size,
                        shuffle=False, drop_last=False, num_workers=workers,
                        pin_memory=device.type == "cuda", **options)
    clock = time.monotonic()
    initial = completed
    for iteration, images in enumerate(loader):
        embedding = model.face_subnet(images.to(device, non_blocking=True)).float()
        if not bool(torch.isfinite(embedding).all()) or bool((embedding.norm(dim=1) < 1e-8).any()):
            raise ValueError("Nonfinite/zero face embedding; no rows may be skipped")
        embedding = F.normalize(embedding, dim=1).cpu().numpy()
        features[completed:completed + len(embedding)] = embedding
        completed += len(embedding)
        if iteration % 50 == 0 or completed == end - start:
            features.flush()
            write_json(status_path, {"protocol": expected, "completed": completed})
            rate = (completed - initial) / max(time.monotonic() - clock, 1e-6)
            print("rank={} extracted={}/{} speed={:.1f} faces/s".format(
                rank, completed, end - start, rate), flush=True)


@torch.no_grad()
def assemble(model, rows, protocol, cache, output, device, cfg):
    if output.exists():
        raise FileExistsError("Do not overwrite an existing bank: " + str(output))
    memory = torch.empty(len(rows), 512, dtype=torch.float32)
    for rank in range(protocol["shards"]):
        path = cache / "faces_{:03d}_of_{:03d}.npy".format(rank, protocol["shards"])
        status = json.loads(path.with_suffix(".json").read_text())
        start, end = len(rows) * rank // protocol["shards"], len(rows) * (rank + 1) // protocol["shards"]
        expected = dict(protocol, start=start, end=end, rank=rank)
        if status["protocol"] != expected or status["completed"] != end - start:
            raise ValueError("Incomplete/incompatible shard: " + str(path))
        array = np.load(path, mmap_mode="r")
        if array.shape != (end - start, 512) or array.dtype != np.float32:
            raise ValueError("Invalid cache dimensions")
        memory[start:end] = torch.from_numpy(array.copy())
    norms = memory.norm(dim=1)
    if not bool(torch.isfinite(memory).all()) or float((norms - 1).abs().max()) > 1e-4:
        raise ValueError("Invalid/non-normalized bank features")
    model.to(device).eval()
    indices = np.unique(np.linspace(0, len(rows) - 1, min(96, len(rows)), dtype=int))
    agreements = []
    for begin in range(0, len(indices), 8):
        chosen = indices[begin:begin + 8]
        images = torch.stack([load_image(rows.iloc[int(i)]["frame_path"], 224) for i in chosen]).to(device)
        actual = F.normalize(model.face_subnet(images).float(), dim=1).cpu()
        agreements.extend(F.cosine_similarity(actual, memory[chosen], dim=1).tolist())
    if min(agreements) < 0.99999:
        raise ValueError("Same-image bank verification failed: minimum cosine=" + str(min(agreements)))
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    sys.path.insert(0, str(CMPC_ROOT))
    import keops_kmeans
    # Same existing cosine objective and first-K initialization; avoid JIT compilation.
    keops_kmeans.LazyTensor = None
    cluster_cfg = cfg.get("bank_build", cfg.get("clustering", {}))
    counts = cluster_cfg.get("num_cluster", [1000, 1500, 2000])
    metric = cluster_cfg.get("metric", "cosine")
    iterations = int(cluster_cfg.get("Niter", 20))
    print("Clustering full bank: N={} K={} metric={} iterations={}".format(
        len(rows), counts, metric, iterations), flush=True)
    clustered = keops_kmeans.run_kmeans(memory.to(device), counts, iterations, 0.2, metric=metric)
    clustered = _to_cpu(clustered)
    for count, assignments, centers in zip(counts, clustered["inst2cluster"], clustered["centroids"]):
        if len(assignments) != len(rows) or centers.shape != (count, 512):
            raise ValueError("Cluster dimensions do not match the full bank")
        if not bool(torch.isfinite(centers).all()) or int(assignments.min()) < 0 or int(assignments.max()) >= count:
            raise ValueError("Invalid cluster centers/assignments")
    metadata = dict(protocol, num_cluster=counts, clustering_metric=metric, clustering_iterations=iterations,
                    clustering_backend="existing_torch_fallback", seed=int(cfg.get("bank_build", {}).get("seed", 0)))
    verification = dict(passed=True, same_image_samples=len(agreements),
                        same_image_cosine_min=min(agreements),
                        same_image_cosine_mean=sum(agreements) / len(agreements),
                        same_image_indices=indices.tolist(), all_rows_finite_and_unit_norm=True,
                        norm_max_error=float((norms - 1).abs().max()),
                        rows=len(rows), identities=int(rows["identity_id"].nunique()),
                        no_rows_skipped=True, strict_checkpoint_load=True)
    def column(name):
        return rows[name].fillna("").astype(str).tolist() if name in rows else [""] * len(rows)
    bank = dict(checkpoint_path=protocol["checkpoint_path"], manifest_file=protocol["manifest_file"],
                split=protocol["split"], face_memory=memory, centroid_result=clustered,
                identities=column("identity_id"), frame_paths=column("frame_path"),
                audio_paths=column("audio_path"), source_videos=column("source_video"),
                metadata=metadata, verification=verification)
    temporary = output.with_suffix(output.suffix + ".tmp")
    save_face_centroid_bank(bank, temporary)
    temporary.replace(output)
    report = dict(metadata=metadata, verification=verification, output=str(output),
                  bank_sha256=sha256_file(output), bank_bytes=output.stat().st_size)
    write_json(output.with_suffix(output.suffix + ".json"), report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--phase", choices=("all", "extract", "assemble"), default="all")
    parser.add_argument("--cache-dir")
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--local_rank", "--local-rank", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cfg = yaml.safe_load(Path(args.config).read_text())
    torch.manual_seed(int(cfg.get("bank_build", {}).get("seed", 0)))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    rows, manifest, split, checkpoint = resolve_inputs(cfg, args.checkpoint)
    model, provenance = load_model(cfg, checkpoint)
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    shards = args.num_shards or int(os.environ.get("WORLD_SIZE", "1"))
    if shards < 1 or not 0 <= rank < shards:
        raise ValueError("Invalid shard count/rank")
    device = torch.device("cuda", local_rank) if cfg.get("device", "cuda").startswith("cuda") else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    protocol = extraction_protocol(rows, manifest, split, provenance, shards)
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache_dir).resolve() if args.cache_dir else output.parent / (output.name + ".features")
    build_cfg = cfg.get("bank_build", {})
    if args.phase in ("all", "extract"):
        if output.exists():
            raise FileExistsError("Verified bank already exists: " + str(output))
        extract(model, rows, protocol, cache, rank, shards, device,
                int(build_cfg.get("batch_size", 64)), int(build_cfg.get("num_workers", 4)))
    if args.phase in ("all", "assemble"):
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise ValueError("Run assemble in one process, after extraction workers finish")
        assemble(model, rows, protocol, cache, output, device, cfg)


if __name__ == "__main__":
    main()
