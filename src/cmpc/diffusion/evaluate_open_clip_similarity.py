"""Explicit OpenCLIP/GELU/FP32 evaluation using the audited local weights.

Use arc2face_copy_for_funasr (Pillow 12.1.1), as in the historical canonical
preprocessing. No automatic CLIP fallback and no network downloads.
CLI arguments are the same as evaluate_clip_similarity.py.
"""
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

try:
    from . import evaluate_clip_similarity as evaluator
except ImportError:
    import evaluate_clip_similarity as evaluator


DIFF = Path(__file__).resolve().parent
EXPECTED_SHA = "e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def load_fixed_open_clip(model_name, device, output_dir):
    import open_clip
    from safetensors.numpy import load_file
    if model_name not in ("ViT-B/32", "ViT-B-32"):
        raise ValueError("This audited protocol supports ViT-B-32 only")
    if importlib.metadata.version("Pillow") != "12.1.1":
        raise RuntimeError("Use arc2face_copy_for_funasr: canonical JPEG preprocessing requires Pillow 12.1.1")
    cache = Path("/home/mjy/.cache/huggingface/hub/models--timm--vit_base_patch32_clip_224.openai/snapshots")
    candidates = sorted(cache.glob("*/open_clip_model.safetensors"))
    if not candidates:
        raise FileNotFoundError("Audited local OpenCLIP checkpoint is missing; no download fallback")
    weights = candidates[0].resolve()
    if digest(weights) != EXPECTED_SHA:
        raise ValueError("Local OpenCLIP weights differ from the audited checkpoint")
    # pretrained='openai' can alter the activation choice in newer OpenCLIP.
    # Build the historical GELU architecture, then strictly load the same tensors.
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained=None, precision="fp32", force_quick_gelu=False)
    state = {key: torch.from_numpy(value) for key, value in load_file(str(weights)).items()
             if key not in ("input_resolution", "context_length", "vocab_size")}
    model.load_state_dict(state, strict=True)
    del state
    if type(model.visual.transformer.resblocks[0].mlp.gelu).__name__ != "GELU":
        raise ValueError("Expected the historical GELU activation")
    model = model.float().to(device).eval()

    canonical = DIFF / "gen_test_results/train_1012_diffusion_lpips0.01_3epoch_continue_5epoch/clip_open_clip_20261104/canonical_inputs.npz"
    historical = DIFF / "gen_test_results/train_1012_diffusion_lpips0.01_3epoch/clip/clip_similarity_metrics.csv"
    with historical.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    indices = np.linspace(0, len(rows) - 1, 32, dtype=int)
    expected = np.asarray([float(rows[i]["clip_cosine"]) for i in indices])
    scores = []
    with np.load(canonical) as tensors, torch.no_grad():
        for start in range(0, 32, 8):
            g = torch.from_numpy(tensors["generated"][start:start + 8]).to(device)
            r = torch.from_numpy(tensors["reference"][start:start + 8]).to(device)
            g = F.normalize(model.encode_image(g).float(), dim=1)
            r = F.normalize(model.encode_image(r).float(), dim=1)
            scores.extend(F.cosine_similarity(g, r, dim=1).cpu().tolist())
    error = float(np.max(np.abs(np.asarray(scores) - expected)))
    if error > 5e-4:
        raise RuntimeError("Historical model calibration failed: max error=" + str(error))
    protocol = dict(backend="open_clip:ViT-B-32", weights=str(weights), weights_sha256=EXPECTED_SHA,
                    precision="fp32", activation="GELU", tf32=False, preprocess=repr(preprocess),
                    python=sys.executable, versions={name: importlib.metadata.version(name)
                    for name in ("torch", "torchvision", "open_clip_torch", "Pillow")},
                    historical_canonical_model_check={"samples": 32, "max_abs_error": error,
                    "tolerance": 5e-4, "passed": True},
                    generated_manifest=ARGS.generated_manifest, batch_size=ARGS.batch_size,
                    max_samples=ARGS.max_samples)
    (output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print("Explicit OpenCLIP ViT-B-32 / GELU / FP32; calibration max error:", error, flush=True)
    return model, preprocess, "open_clip:ViT-B-32"


if __name__ == "__main__":
    torch.set_num_threads(2)
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    ARGS = evaluator.parse_args()
    output = Path(ARGS.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    evaluator.parse_args = lambda: ARGS
    evaluator.load_clip_backend = lambda model_name, device: load_fixed_open_clip(model_name, device, output)
    evaluator.main()
