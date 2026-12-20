from pathlib import Path
import sys

import torch
import torch.nn.functional as F

try:
    from .dataset import VoiceFaceManifestDataset
except ImportError:  # pragma: no cover
    from dataset import VoiceFaceManifestDataset


def _to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: _to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(v) for v in value)
    return value


def add_sys_path(path):
    if not path:
        return
    path = str(Path(path).expanduser())
    if path not in sys.path:
        sys.path.insert(0, path)


@torch.no_grad()
def build_face_centroid_bank(
    cmpc_model,
    manifest_file,
    checkpoint_path,
    split="train",
    device="cuda",
    batch_size=32,
    num_workers=4,
    image_size=224,
    top_k=None,
    cmpc_experiment_root=None,
):
    from torch.utils.data import DataLoader
    add_sys_path(cmpc_experiment_root)
    from keops_kmeans import run_kmeans

    dataset = VoiceFaceManifestDataset(manifest_file, split=split, image_size=image_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    cmpc_model = cmpc_model.to(device).eval()

    face_rows = []
    identity_rows = []
    for batch in loader:
        frame = batch["image"].to(device)
        face_emb = cmpc_model.face_subnet(frame)
        face_rows.append(face_emb.detach().cpu())
        identity_rows.extend(list(batch["identity_id"]))

    face_memory = torch.cat(face_rows, dim=0)
    face_memory = F.normalize(face_memory, dim=1)
    cluster_sizes = top_k or [1000, 2000, 4000]
    centroid_result = run_kmeans(face_memory, cluster_sizes, Niter=20, temperature=0.2, verbose=True)
    bank = {
        "checkpoint_path": checkpoint_path,
        "manifest_file": str(manifest_file),
        "split": split,
        "face_memory": face_memory,
        "centroid_result": _to_cpu(centroid_result),
        "identities": identity_rows,
        # The dataloader is deterministic (shuffle=False), so these rows
        # align with face_memory and inst2cluster entries.
        "frame_paths": dataset.df[dataset.frame_key].astype(str).tolist(),
        "audio_paths": dataset.df[dataset.audio_key].astype(str).tolist(),
        "source_videos": dataset.df["source_video"].astype(str).tolist()
        if "source_video" in dataset.df.columns
        else [""] * len(dataset),
    }
    return bank


def save_face_centroid_bank(bank, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, output_path)
