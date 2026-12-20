from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Iterable, Optional
import importlib

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

try:
    from .conditioning_protocol import load_cmpc_weights, validate_checkpoint_conditioning
except ImportError:
    from conditioning_protocol import load_cmpc_weights, validate_checkpoint_conditioning


def add_sys_path(path):
    if not path:
        return
    path = str(Path(path).expanduser())
    if path not in sys.path:
        sys.path.insert(0, path)


def resolve_path(path, base):
    path = Path(path).expanduser()
    return path if path.is_absolute() else base / path


def resolve_existing_path(path, preferred_base, fallback_base=None):
    candidate = Path(path).expanduser()
    if candidate.is_absolute() and candidate.exists():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    preferred = preferred_base / candidate
    if preferred.exists():
        return preferred
    if fallback_base is not None:
        fallback = fallback_base / candidate
        if fallback.exists():
            return fallback
    return preferred


def load_config(path):
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def select_latest_checkpoint(path):
    path = Path(path).expanduser()
    if path.is_file():
        return path
    if not path.exists():
        raise FileNotFoundError(path)
    candidates = sorted(path.glob("diffusion_step_*.pth.tar"))
    if not candidates:
        candidates = sorted(path.glob("*.pth.tar"))
    if not candidates:
        raise FileNotFoundError(f"No checkpoint files found in {path}")
    return candidates[-1]


def normalize_state_dict_keys(state_dict):
    normalized = {}
    for key, value in state_dict.items():
        key = key[7:] if isinstance(key, str) and key.startswith("module.") else key
        normalized[key] = value
    return normalized


def get_obj_from_str(string):
    module, cls = string.rsplit(".", 1)
    return getattr(importlib.import_module(module), cls)


def instantiate_from_target(cfg):
    if "target" not in cfg:
        raise KeyError("Expected a config with 'target'.")
    cls = get_obj_from_str(cfg["target"])
    return cls(**cfg.get("params", {}))


def tensor_to_uint8(tensor):
    tensor = tensor.detach().float().cpu().clamp(-1.0, 1.0)
    array = ((tensor + 1.0) * 127.5).round().clamp(0, 255).byte()
    array = array.permute(1, 2, 0).numpy()
    return array


def save_image(tensor, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(tensor_to_uint8(tensor)).save(path)


def load_rgb_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def load_face_tensor(path, face_size=(224, 224)):
    image = load_rgb_image(path).resize(tuple(face_size))
    image = np.asarray(image, dtype=np.float32)
    image = np.transpose(image, (2, 0, 1))
    image = (image - 127.5) / 127.5
    return torch.from_numpy(image.astype(np.float32))


class GeneratedFaceManifestDataset(Dataset):
    def __init__(self, manifest_file, face_size=(224, 224)):
        self.manifest_file = str(manifest_file)
        self.df = pd.read_csv(self.manifest_file).reset_index(drop=True)
        self.face_size = tuple(face_size)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        generated_path = row["generated_path"]
        reference_path = row["reference_path"]
        sample = {
            "generated": load_face_tensor(generated_path, self.face_size),
            "reference": load_face_tensor(reference_path, self.face_size),
            "identity_id": str(row["identity_id"]),
            "split": str(row.get("split", "")),
            "generated_path": generated_path,
            "reference_path": reference_path,
            "audio_path": row.get("audio_path", ""),
            "source_video": row.get("source_video", ""),
        }
        return sample


class ClipPairManifestDataset(Dataset):
    def __init__(self, manifest_file, max_samples=0):
        if isinstance(manifest_file, pd.DataFrame):
            self.manifest_file = ""
            self.df = manifest_file.reset_index(drop=True).copy()
        else:
            self.manifest_file = str(manifest_file)
            self.df = pd.read_csv(self.manifest_file).reset_index(drop=True)
        if max_samples:
            self.df = self.df.iloc[: max_samples].reset_index(drop=True)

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


def load_clip_backend(model_name, device):
    errors = []
    try:
        import clip

        model, preprocess = clip.load(model_name, device=device, jit=False)
        model.eval()
        return model, preprocess, f"clip:{model_name}"
    except Exception as exc:
        errors.append(f"clip: {exc}")

    try:
        import open_clip

        open_clip_name = model_name.replace("/", "-")
        model, _, preprocess = open_clip.create_model_and_transforms(open_clip_name, pretrained="openai")
        model = model.to(device)
        model.eval()
        return model, preprocess, f"open_clip:{open_clip_name}"
    except Exception as exc:
        errors.append(f"open_clip: {exc}")

    raise RuntimeError(
        f"Failed to load CLIP backend for model '{model_name}'. " + " | ".join(errors)
    )


class PrototypeConditionProjector(nn.Module):
    def __init__(self, audio_dim, proto_dim, context_dim, num_proto_tokens, face_dim=None, num_face_tokens=0):
        super().__init__()
        if num_proto_tokens < 1:
            raise ValueError("num_proto_tokens must be >= 1")
        if num_face_tokens < 0:
            raise ValueError("num_face_tokens must be >= 0")
        face_dim = proto_dim if face_dim is None else face_dim
        self.audio_proj = nn.Linear(audio_dim, context_dim)
        self.proto_proj = nn.Linear(proto_dim, context_dim)
        self.face_proj = nn.Linear(face_dim, context_dim)
        self.type_embed = nn.Embedding(3, context_dim)
        self.rank_embed = nn.Embedding(num_proto_tokens, context_dim)
        self.face_rank_embed = nn.Embedding(max(1, num_face_tokens), context_dim)

    def forward(self, audio_emb, proto_embs, proto_weights=None, face_embs=None, face_weights=None):
        audio_token = self.audio_proj(audio_emb).unsqueeze(1) + self.type_embed.weight[0].view(1, 1, -1)

        if proto_embs.shape[1] > self.rank_embed.num_embeddings:
            raise ValueError(
                "Received {} prototype tokens, but the projector only supports {}. "
                "Set model.num_proto_tokens >= prototype_bank.top_k.".format(
                    proto_embs.shape[1], self.rank_embed.num_embeddings
                )
            )
        proto_tokens = self.proto_proj(proto_embs)
        proto_tokens = (
            proto_tokens
            + self.rank_embed.weight[: proto_tokens.shape[1]].unsqueeze(0)
            + self.type_embed.weight[1].view(1, 1, -1)
        )
        if proto_weights is not None:
            proto_tokens = proto_tokens * proto_weights.unsqueeze(-1)

        tokens = [audio_token, proto_tokens]
        if face_embs is not None and face_embs.shape[1] > 0:
            if face_embs.shape[1] > self.face_rank_embed.num_embeddings:
                raise ValueError(
                    "Received {} reranked face tokens, but the projector only supports {}. "
                    "Set model.num_face_tokens >= prototype_bank.rerank_top_k.".format(
                        face_embs.shape[1], self.face_rank_embed.num_embeddings
                    )
                )
            face_tokens = self.face_proj(face_embs)
            face_tokens = (
                face_tokens
                + self.face_rank_embed.weight[: face_tokens.shape[1]].unsqueeze(0)
                + self.type_embed.weight[2].view(1, 1, -1)
            )
            if face_weights is not None:
                face_tokens = face_tokens * face_weights.unsqueeze(-1)
            tokens.append(face_tokens)

        return torch.cat(tokens, dim=1)


def _normalize_bank_tensor(value, device):
    value = value.to(device)
    return F.normalize(value, dim=1)


def get_face_memory_bank(prototype_bank, device):
    if "face_memory" in prototype_bank:
        if prototype_bank.get("_runtime_prepared"):
            return prototype_bank["face_memory"].to(device)
        return _normalize_bank_tensor(prototype_bank["face_memory"], device)
    prototypes = get_face_prototype_bank(prototype_bank, device)
    if prototypes is None:
        raise KeyError("prototype_bank must contain 'face_memory' or face centroids")
    return prototypes


def get_face_prototype_bank(prototype_bank, device, centroid_level=-1):
    for result_key in ("face_cluster_result", "centroid_result"):
        cluster_result = prototype_bank.get(result_key)
        if not isinstance(cluster_result, dict) or "centroids" not in cluster_result:
            continue
        centroids = cluster_result["centroids"]
        if isinstance(centroids, (list, tuple)):
            if not centroids:
                continue
            level = int(centroid_level)
            if level < 0:
                level = len(centroids) + level
            if level < 0 or level >= len(centroids):
                raise ValueError(
                    "centroid_level={} is out of range for {} centroid levels".format(
                        centroid_level, len(centroids)
                    )
                )
            centroids = centroids[level]
        if prototype_bank.get("_runtime_prepared"):
            return centroids.to(device)
        return _normalize_bank_tensor(centroids, device)
    return None


def get_face_cluster_assignments(prototype_bank, device, centroid_level=-1):
    for result_key in ("face_cluster_result", "centroid_result"):
        cluster_result = prototype_bank.get(result_key)
        if not isinstance(cluster_result, dict) or "inst2cluster" not in cluster_result:
            continue
        assignments = cluster_result["inst2cluster"]
        if isinstance(assignments, (list, tuple)):
            if not assignments:
                continue
            level = int(centroid_level)
            if level < 0:
                level = len(assignments) + level
            assignments = assignments[level]
        return assignments.to(device=device, dtype=torch.long)
    return None


def prepare_runtime_prototype_bank(prototype_bank, device):
    prepared = dict(prototype_bank)
    prepared["_runtime_prepared"] = True
    if "face_memory" in prepared:
        prepared["face_memory"] = _normalize_bank_tensor(prepared["face_memory"], device)

    for result_key in ("face_cluster_result", "centroid_result"):
        cluster_result = prepared.get(result_key)
        if not isinstance(cluster_result, dict) or "centroids" not in cluster_result:
            continue
        cluster_result = dict(cluster_result)
        centroids = cluster_result["centroids"]
        assignments = cluster_result.get("inst2cluster")
        if isinstance(centroids, (list, tuple)):
            cluster_result["centroids"] = [_normalize_bank_tensor(item, device) for item in centroids]
        else:
            cluster_result["centroids"] = _normalize_bank_tensor(centroids, device)
        if assignments is not None:
            if isinstance(assignments, (list, tuple)):
                cluster_result["inst2cluster"] = [item.to(device=device, dtype=torch.long) for item in assignments]
            else:
                cluster_result["inst2cluster"] = assignments.to(device=device, dtype=torch.long)
        prepared[result_key] = cluster_result

    return prepared


def weighted_average_embeddings(embs, weights):
    return F.normalize((embs * weights.unsqueeze(-1)).sum(dim=1), dim=1)


class DiffusionSchedule(nn.Module):
    def __init__(self, timesteps=1000, linear_start=1e-4, linear_end=2e-2):
        super().__init__()
        betas = torch.linspace(linear_start, linear_end, timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

    def q_sample(self, x_start, t, noise):
        shape = (x_start.shape[0],) + (1,) * (x_start.ndim - 1)
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].view(*shape)
        sqrt_one_minus_t = self.sqrt_one_minus_alphas_cumprod[t].view(*shape)
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_t * noise

    def predict_start_from_noise(self, x_t, t, noise):
        shape = (x_t.shape[0],) + (1,) * (x_t.ndim - 1)
        sqrt_alpha_t = self.sqrt_alphas_cumprod[t].view(*shape)
        sqrt_one_minus_t = self.sqrt_one_minus_alphas_cumprod[t].view(*shape)
        return (x_t - sqrt_one_minus_t * noise) / sqrt_alpha_t.clamp_min(1e-8)


class DiffusionTrainer(nn.Module):
    def __init__(
        self,
        unet,
        vae,
        cmpc_model,
        projector,
        schedule,
        context_dim,
        top_k=4,
        proto_temperature=0.2,
        proto_loss_weight=0.05,
        ref_top_k=0,
        rerank_pool_size=64,
        rerank_temperature=0.2,
        rerank_audio_weight=0.7,
        rerank_proto_weight=0.3,
        ref_loss_weight=0.0,
        face_condition_dropout=0.3,
        centroid_level=-1,
        latent_scale_factor=1.0,
        cmpc_face_size=224,
    ):
        super().__init__()
        self.unet = unet
        self.vae = vae
        self.cmpc_model = cmpc_model
        self.projector = projector
        self.schedule = schedule
        self.context_dim = context_dim
        self.top_k = top_k
        self.proto_temperature = proto_temperature
        self.proto_loss_weight = proto_loss_weight
        self.ref_top_k = ref_top_k
        self.rerank_pool_size = rerank_pool_size
        self.rerank_temperature = rerank_temperature
        self.rerank_audio_weight = rerank_audio_weight
        self.rerank_proto_weight = rerank_proto_weight
        self.ref_loss_weight = ref_loss_weight
        self.face_condition_dropout = face_condition_dropout
        self.centroid_level = centroid_level
        self.latent_scale_factor = latent_scale_factor
        self.cmpc_face_size = cmpc_face_size

    def train(self, mode=True):
        super().train(mode)
        self.vae.eval()
        self.cmpc_model.eval()
        return self

    def select_condition_inputs(self, audio_emb, prototype_bank):
        audio_norm = F.normalize(audio_emb, dim=1)
        proto_bank = get_face_prototype_bank(
            prototype_bank,
            audio_emb.device,
            centroid_level=self.centroid_level,
        )
        if proto_bank is None:
            proto_bank = get_face_memory_bank(prototype_bank, audio_emb.device)

        proto_sim = torch.mm(audio_norm, proto_bank.t())
        proto_topk = proto_sim.topk(k=min(self.top_k, proto_bank.shape[0]), dim=1)
        proto_weights = F.softmax(proto_topk.values / self.proto_temperature, dim=1)
        proto_embs = proto_bank[proto_topk.indices]
        proto_target = weighted_average_embeddings(proto_embs, proto_weights)
        nearest_proto = proto_bank[proto_topk.indices[:, 0]]

        ref_embs = None
        ref_weights = None
        ref_target = None
        cond_ref_weights = None
        face_keep_ratio = torch.ones((), device=audio_emb.device, dtype=audio_emb.dtype)
        if self.ref_top_k > 0:
            face_bank = get_face_memory_bank(prototype_bank, audio_emb.device)
            pool_k = min(max(self.rerank_pool_size, self.ref_top_k), face_bank.shape[0])
            assignments = get_face_cluster_assignments(
                prototype_bank, audio_emb.device, centroid_level=self.centroid_level
            )
            if assignments is not None and assignments.numel() == face_bank.shape[0]:
                candidate_rows, audio_score_rows, proto_score_rows = [], [], []
                for batch_idx in range(audio_norm.shape[0]):
                    cluster_id = proto_topk.indices[batch_idx, 0]
                    member_idx = torch.nonzero(assignments == cluster_id, as_tuple=False).flatten()
                    if member_idx.numel() == 0:
                        member_idx = torch.arange(face_bank.shape[0], device=face_bank.device)
                    member_embs = face_bank.index_select(0, member_idx)
                    member_audio_scores = torch.mv(member_embs, audio_norm[batch_idx])
                    candidate_count = min(pool_k, member_embs.shape[0])
                    selected = member_audio_scores.topk(candidate_count, dim=0)
                    selected_embs = member_embs.index_select(0, selected.indices)
                    selected_audio = selected.values
                    selected_proto = torch.mv(selected_embs, nearest_proto[batch_idx])
                    if candidate_count < pool_k:
                        pad = pool_k - candidate_count
                        selected_embs = torch.cat([selected_embs, selected_embs[-1:].expand(pad, -1)], dim=0)
                        selected_audio = torch.cat([selected_audio, selected_audio[-1:].expand(pad)], dim=0)
                        selected_proto = torch.cat([selected_proto, selected_proto[-1:].expand(pad)], dim=0)
                    candidate_rows.append(selected_embs)
                    audio_score_rows.append(selected_audio)
                    proto_score_rows.append(selected_proto)
                candidate_embs = torch.stack(candidate_rows, dim=0)
                candidate_audio_scores = torch.stack(audio_score_rows, dim=0)
                candidate_proto_scores = torch.stack(proto_score_rows, dim=0)
            else:
                face_audio_sim = torch.mm(audio_norm, face_bank.t())
                candidate = face_audio_sim.topk(k=pool_k, dim=1)
                candidate_embs = face_bank[candidate.indices]
                candidate_audio_scores = candidate.values
                candidate_proto_scores = (candidate_embs * nearest_proto.unsqueeze(1)).sum(dim=2)
            rerank_scores = (
                self.rerank_audio_weight * candidate_audio_scores
                + self.rerank_proto_weight * candidate_proto_scores
            )
            ref_topk = rerank_scores.topk(k=min(self.ref_top_k, candidate_embs.shape[1]), dim=1)
            gather_index = ref_topk.indices.unsqueeze(-1).expand(-1, -1, candidate_embs.shape[-1])
            ref_embs = torch.gather(candidate_embs, dim=1, index=gather_index)
            ref_weights = F.softmax(ref_topk.values / self.rerank_temperature, dim=1)
            ref_target = weighted_average_embeddings(ref_embs, ref_weights)
            cond_ref_weights = ref_weights
            if self.training and self.face_condition_dropout > 0:
                keep = (
                    torch.rand(ref_weights.shape[0], 1, device=ref_weights.device)
                    >= self.face_condition_dropout
                ).to(dtype=ref_weights.dtype)
                face_keep_ratio = keep.mean()
                cond_ref_weights = ref_weights * keep

        cond = self.projector(
            audio_emb,
            proto_embs,
            proto_weights,
            face_embs=ref_embs,
            face_weights=cond_ref_weights,
        )
        return {
            "cond": cond,
            "proto_target": proto_target,
            "ref_target": ref_target,
            "face_keep_ratio": face_keep_ratio,
        }

    def build_condition(self, audio, prototype_bank, apply_face_dropout=False):
        was_training = self.training
        if not apply_face_dropout:
            self.eval()
        audio_emb = self.cmpc_model.voice_subnet(audio)
        condition_pack = self.select_condition_inputs(audio_emb, prototype_bank)
        if was_training:
            self.train()
        return condition_pack["cond"]

    def forward(self, batch, prototype_bank):
        image = batch["image"]
        audio = batch["audio"]
        z0 = self.vae.encode(image)
        if hasattr(z0, "sample"):
            z0 = z0.sample()
        z0 = z0 * self.latent_scale_factor
        noise = torch.randn_like(z0)
        t = torch.randint(0, self.schedule.betas.shape[0], (z0.shape[0],), device=z0.device).long()
        zt = self.schedule.q_sample(z0, t, noise)
        audio_emb = self.cmpc_model.voice_subnet(audio)
        condition_pack = self.select_condition_inputs(audio_emb, prototype_bank)
        cond = condition_pack["cond"]
        pred = self.unet(zt, t, context=cond)
        loss_diff = F.mse_loss(pred, noise)
        x0_pred = self.schedule.predict_start_from_noise(zt, t, pred)
        x_hat = self.vae.decode(x0_pred / self.latent_scale_factor)
        if isinstance(x_hat, (tuple, list)):
            x_hat = x_hat[0]
        if x_hat.shape[-1] != self.cmpc_face_size or x_hat.shape[-2] != self.cmpc_face_size:
            x_hat = F.interpolate(
                x_hat,
                size=(self.cmpc_face_size, self.cmpc_face_size),
                mode="bilinear",
                align_corners=False,
            )
        face_hat = self.cmpc_model.face_subnet(x_hat)
        face_hat = F.normalize(face_hat, dim=1)
        loss_proto = 1.0 - F.cosine_similarity(face_hat, condition_pack["proto_target"], dim=1).mean()
        loss_ref = torch.zeros((), device=loss_diff.device, dtype=loss_diff.dtype)
        if condition_pack["ref_target"] is not None:
            loss_ref = 1.0 - F.cosine_similarity(face_hat, condition_pack["ref_target"], dim=1).mean()
        loss = loss_diff + self.proto_loss_weight * loss_proto + self.ref_loss_weight * loss_ref
        return loss, {
            "loss_diff": loss_diff.detach(),
            "loss_proto": loss_proto.detach(),
            "loss_ref": loss_ref.detach(),
            "face_keep": condition_pack["face_keep_ratio"].detach(),
        }


def load_diffusion_trainer(cfg, checkpoint_path=None, device="cuda", load_base_weights=False):
    paths = cfg.get("paths", {})
    add_sys_path(paths.get("cmpc_experiment_root"))
    add_sys_path(paths.get("voice2visage_root"))
    from ldm.util import instantiate_from_config

    vae = instantiate_from_config(cfg["vae"])
    cmpc_model = instantiate_from_config(cfg["cmpc"])
    unet = instantiate_from_config(cfg["unet"])

    if load_base_weights:
        cmpc_ckpt = cfg.get("cmpc_checkpoint")
        if cmpc_ckpt:
            if cfg.get("cmpc_strict_load", False):
                load_cmpc_weights(cmpc_model, cmpc_ckpt)
            else:
                ckp = torch.load(cmpc_ckpt, map_location="cpu")
                cmpc_state = ckp.get("model", ckp)
                cmpc_model.load_state_dict(normalize_state_dict_keys(cmpc_state), strict=False)
                del ckp, cmpc_state
        vae_ckpt = cfg["vae"]["params"].get("ckpt_path")
        if vae_ckpt:
            vckp = torch.load(vae_ckpt, map_location="cpu")
            vae_state = vckp.get("state_dict", vckp.get("model", vckp))
            vae.load_state_dict(normalize_state_dict_keys(vae_state), strict=False)

    projector = PrototypeConditionProjector(
        audio_dim=cfg["model"]["audio_dim"],
        proto_dim=cfg["model"]["proto_dim"],
        context_dim=cfg["model"]["context_dim"],
        num_proto_tokens=max(
            int(cfg["model"].get("num_proto_tokens", 1)),
            int(cfg["prototype_bank"]["top_k"]),
        ),
        face_dim=cfg["model"].get("face_dim", cfg["model"]["proto_dim"]),
        num_face_tokens=max(
            int(cfg["model"].get("num_face_tokens", 0)),
            int(cfg["prototype_bank"].get("rerank_top_k", 0)),
        ),
    )
    schedule = DiffusionSchedule(
        timesteps=cfg["training"]["timesteps"],
        linear_start=cfg["training"].get("linear_start", 1e-4),
        linear_end=cfg["training"].get("linear_end", 2e-2),
    )
    trainer = DiffusionTrainer(
        unet,
        vae,
        cmpc_model,
        projector,
        schedule,
        cfg["model"]["context_dim"],
        top_k=cfg["prototype_bank"]["top_k"],
        proto_temperature=cfg["prototype_bank"].get("temperature", 0.2),
        proto_loss_weight=cfg["training"].get("proto_loss_weight", 0.05),
        ref_top_k=cfg["prototype_bank"].get("rerank_top_k", 0),
        rerank_pool_size=cfg["prototype_bank"].get("rerank_pool_size", 64),
        rerank_temperature=cfg["prototype_bank"].get("rerank_temperature", cfg["prototype_bank"].get("temperature", 0.2)),
        rerank_audio_weight=cfg["prototype_bank"].get("rerank_audio_weight", 0.7),
        rerank_proto_weight=cfg["prototype_bank"].get("rerank_proto_weight", 0.3),
        ref_loss_weight=cfg["training"].get("ref_loss_weight", 0.0),
        face_condition_dropout=cfg["training"].get("face_condition_dropout", 0.3),
        centroid_level=cfg["prototype_bank"].get("centroid_level", -1),
        latent_scale_factor=cfg["model"].get("latent_scale_factor", 1.0),
        cmpc_face_size=cfg["model"].get("cmpc_face_size", 224),
    )

    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        if checkpoint_path.is_file():
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            validate_checkpoint_conditioning(cfg, checkpoint)
            state_dict = checkpoint.get("trainer", checkpoint.get("state_dict", checkpoint.get("model", checkpoint)))
            missing, unexpected = trainer.load_state_dict(normalize_state_dict_keys(state_dict), strict=False)
            if missing or unexpected:
                print(
                    "Loaded diffusion checkpoint with non-strict state dict: "
                    f"missing={len(missing)}, unexpected={len(unexpected)}"
                )

    trainer = trainer.to(device).eval()
    return trainer


def load_cmpc_model(cfg, checkpoint_path, device="cuda"):
    add_sys_path(cfg.get("paths", {}).get("cmpc_experiment_root"))
    model_cfg = cfg.get("cmpc") or cfg.get("model")
    if not model_cfg:
        raise KeyError("Could not find a CMPC model config in cfg['cmpc'] or cfg['model'].")
    if "target" in model_cfg:
        model = instantiate_from_target(model_cfg)
    else:
        import models as cmpc_models

        model = cmpc_models.__dict__[model_cfg["arch"]](**model_cfg["args"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("model", checkpoint)
    model.load_state_dict(normalize_state_dict_keys(state_dict), strict=False)
    model = model.to(device).eval()
    return model


def make_ddim_timesteps(num_ddim_timesteps, num_ddpm_timesteps):
    if num_ddim_timesteps <= 0:
        raise ValueError("num_ddim_timesteps must be positive")
    if num_ddim_timesteps > num_ddpm_timesteps:
        num_ddim_timesteps = num_ddpm_timesteps
    timesteps = np.linspace(0, num_ddpm_timesteps - 1, num=num_ddim_timesteps, dtype=np.int64)
    timesteps = np.unique(timesteps)
    if timesteps[-1] != num_ddpm_timesteps - 1:
        timesteps = np.concatenate([timesteps, np.array([num_ddpm_timesteps - 1], dtype=np.int64)])
    return timesteps.tolist()


@torch.no_grad()
def sample_ddim(trainer, cond, shape, num_steps=100, eta=0.0):
    device = cond.device
    schedule = trainer.schedule
    timesteps = make_ddim_timesteps(num_steps, schedule.betas.shape[0])
    x = torch.randn(shape, device=device)

    for index in reversed(range(len(timesteps))):
        t = timesteps[index]
        t_prev = timesteps[index - 1] if index > 0 else 0
        t_tensor = torch.full((shape[0],), t, device=device, dtype=torch.long)
        eps = trainer.unet(x, t_tensor, context=cond)
        alpha_t = schedule.alphas_cumprod[t]
        alpha_prev = schedule.alphas_cumprod[t_prev] if index > 0 else torch.tensor(1.0, device=device)
        alpha_t = alpha_t.to(device=device, dtype=x.dtype)
        alpha_prev = alpha_prev.to(device=device, dtype=x.dtype)
        sqrt_one_minus_alpha_t = torch.sqrt((1.0 - alpha_t).clamp_min(0.0))
        pred_x0 = (x - sqrt_one_minus_alpha_t * eps) / torch.sqrt(alpha_t.clamp_min(1e-8))
        sigma = eta * torch.sqrt(
            ((1.0 - alpha_prev) / (1.0 - alpha_t).clamp_min(1e-8))
            * (1.0 - alpha_t / alpha_prev.clamp_min(1e-8))
        )
        dir_xt = torch.sqrt((1.0 - alpha_prev - sigma**2).clamp_min(0.0)) * eps
        x = torch.sqrt(alpha_prev) * pred_x0 + dir_xt
        if index > 0 and eta > 0.0:
            x = x + sigma * torch.randn_like(x)
    return x


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
