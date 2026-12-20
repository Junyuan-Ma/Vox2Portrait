import argparse
from collections import deque
import logging
import math
from pathlib import Path
import pprint
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

try:
    from .dataset import VoiceFaceManifestDataset, audio_dataset_options
    from .conditioning_protocol import (load_cmpc_weights, validate_bank_protocol,
                                        validate_checkpoint_conditioning)
    from .identity_loss import build_identity_model, arcface_identity_loss, identity_warmup_scale
    from .distributed_training import (OffsetDistributedSampler, setup_distributed, wrap_distributed,
                                       resolve_intervals, reduce_training_metrics, validate_resume_layout)
except ImportError:  # pragma: no cover
    from dataset import VoiceFaceManifestDataset, audio_dataset_options
    from conditioning_protocol import (load_cmpc_weights, validate_bank_protocol,
                                       validate_checkpoint_conditioning)
    from identity_loss import build_identity_model, arcface_identity_loss, identity_warmup_scale
    from distributed_training import (OffsetDistributedSampler, setup_distributed, wrap_distributed,
                                      resolve_intervals, reduce_training_metrics, validate_resume_layout)


def add_sys_path(path):
    if not path:
        return
    path = str(Path(path).expanduser())
    if path not in sys.path:
        sys.path.insert(0, path)


class AverageMeter:
    """Track the current value and a bounded moving average."""

    def __init__(self, name, fmt=":.4f", window_size=100):
        self.name = name
        self.fmt = fmt
        self.window_size = window_size
        self.values = deque(maxlen=window_size)
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.values.clear()

    def update(self, value):
        self.val = float(value)
        self.values.append(self.val)
        self.avg = sum(self.values) / len(self.values)

    def __str__(self):
        spec = self.fmt[1:] if self.fmt.startswith(":") else self.fmt
        return f"{self.name} {format(self.val, spec)} ({format(self.avg, spec)})"


def create_logger(log_path, is_main=True):
    logger = logging.getLogger("diffusion_train")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
    if not is_main:
        logger.addHandler(logging.NullHandler())
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s %(message)s",
        datefmt="%m%d-%H:%M:%S",
    )
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    return logger


def log_meter_line(logger, step, total_steps, epoch, total_epochs, step_in_epoch, steps_per_epoch, meters, lr):
    meter_text = "  ".join(str(meter) for meter in meters)
    logger.info(
        "[train][%d/%d][epoch %d/%d step %d/%d]  LR %.2e  %s",
        step + 1,
        total_steps,
        epoch + 1,
        total_epochs,
        step_in_epoch + 1,
        steps_per_epoch,
        lr,
        meter_text,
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
    """Return instance-to-cluster assignments for prototype-conditioned retrieval."""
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
            if level < 0 or level >= len(assignments):
                raise ValueError(
                    "centroid_level={} is out of range for {} assignment levels".format(
                        centroid_level, len(assignments)
                    )
                )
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


def cleanup_legacy_diffusion_checkpoints(output_dir):
    removed = 0
    for ckpt_path in output_dir.glob("diffusion_step_*.pth.tar"):
        try:
            ckpt_path.unlink()
            removed += 1
        except FileNotFoundError:
            continue
    return removed


def resolve_training_schedule(cfg, dataloader, override_epochs=None):
    steps_per_epoch = len(dataloader)
    if steps_per_epoch <= 0:
        raise RuntimeError(
            "Training dataloader has zero batches. Check data.batch_size, drop_last, and manifest filtering."
        )

    training_cfg = cfg["training"]
    configured_epochs = override_epochs
    if configured_epochs is None:
        configured_epochs = training_cfg.get("epochs")

    if configured_epochs is not None:
        total_epochs = int(configured_epochs)
        if total_epochs < 1:
            raise ValueError("training.epochs / --epochs must be >= 1.")
        total_steps = total_epochs * steps_per_epoch
        schedule_mode = "epochs"
    else:
        max_steps = int(training_cfg.get("max_steps", 0) or 0)
        if max_steps > 0:
            total_steps = max_steps
            total_epochs = (total_steps + steps_per_epoch - 1) // steps_per_epoch
            schedule_mode = "max_steps"
        else:
            total_epochs = 1
            total_steps = steps_per_epoch
            schedule_mode = "one_epoch"

    return {
        "mode": schedule_mode,
        "steps_per_epoch": steps_per_epoch,
        "total_epochs": total_epochs,
        "total_steps": total_steps,
    }


def build_lpips_model(training_cfg):
    loss_weight = float(training_cfg.get("lpips_loss_weight", 0.0) or 0.0)
    if loss_weight <= 0.0:
        return None

    try:
        import lpips
    except Exception as exc:
        raise RuntimeError(
            "LPIPS is enabled (training.lpips_loss_weight > 0), but the 'lpips' package "
            "is unavailable. Install it in the training environment with 'pip install lpips'."
        ) from exc

    net_name = str(training_cfg.get("lpips_net", "alex")).lower()
    if net_name not in {"alex", "vgg", "squeeze"}:
        raise ValueError("training.lpips_net must be one of: alex, vgg, squeeze.")

    model = lpips.LPIPS(net=net_name)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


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
        lpips_model=None,
        lpips_loss_weight=0.0,
        identity_model=None,
        identity_loss_weight=0.0,
        identity_min_snr=0.0,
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
        # Keep LPIPS outside the trainer module tree so old checkpoints and
        # optimizer parameter groups remain compatible when it is enabled.
        self.__dict__["lpips_model"] = lpips_model
        self.lpips_loss_weight = float(lpips_loss_weight)
        if self.lpips_loss_weight < 0.0:
            raise ValueError("lpips_loss_weight must be >= 0.")
        # Keep the fixed teacher out of state_dict/optimizer for old checkpoint compatibility.
        self.__dict__["identity_model"] = identity_model
        self.identity_loss_weight = float(identity_loss_weight)
        self.identity_min_snr = float(identity_min_snr)
        self.distributed_identity = False
        if not math.isfinite(self.identity_loss_weight) or self.identity_loss_weight < 0:
            raise ValueError("identity_loss_weight must be finite and nonnegative")
        if not math.isfinite(self.identity_min_snr) or self.identity_min_snr < 0:
            raise ValueError("identity_min_snr must be finite and nonnegative")
        if self.identity_loss_weight > 0 and identity_model is None:
            raise ValueError("An explicit pretrained teacher is required for identity loss")
        if identity_model is not None:
            identity_model.eval()
            for parameter in identity_model.parameters():
                parameter.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.vae.eval()
        self.cmpc_model.eval()
        if self.lpips_model is not None:
            self.lpips_model.eval()
        if self.identity_model is not None:
            self.identity_model.eval()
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
        # The nearest prototype selects the candidate face cluster.  Keep the
        # top-k prototype tokens above for the diffusion condition, but do not
        # use their weighted mean to define the instance retrieval pool.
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
                # VoiceStyle-inspired two-stage retrieval:
                # audio -> nearest prototype -> prototype cluster -> instances.
                # The loop is over the batch, not the bank, avoiding an
                # expensive [batch, num_instances] cluster mask.
                candidate_rows = []
                audio_score_rows = []
                proto_score_rows = []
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
                    # Pad very small clusters so the token count stays fixed.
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
                # Backward-compatible fallback for old banks without
                # inst2cluster metadata.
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

    def forward(self, batch, prototype_bank, identity_scale=1.0):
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
        decoded = self.vae.decode(x0_pred / self.latent_scale_factor)
        if isinstance(decoded, (tuple, list)):
            decoded = decoded[0]
        # Identity uses the decoded image before the legacy CMPC/LPIPS resize.
        loss_identity = torch.zeros((), device=loss_diff.device, dtype=loss_diff.dtype)
        identity_active = torch.zeros_like(loss_identity)
        identity_weight = self.identity_loss_weight * float(identity_scale)
        if identity_weight > 0:
            alpha_bar = self.schedule.alphas_cumprod[t]
            snr = alpha_bar / (1.0 - alpha_bar).clamp_min(1e-8)
            loss_identity, identity_active = arcface_identity_loss(
                self.identity_model, decoded, image, snr, self.identity_min_snr,
                distributed=self.distributed_identity and self.training,
            )
        x_hat = decoded
        if x_hat.shape[-1] != self.cmpc_face_size or x_hat.shape[-2] != self.cmpc_face_size:
            x_hat = F.interpolate(
                x_hat,
                size=(self.cmpc_face_size, self.cmpc_face_size),
                mode="bilinear",
                align_corners=False,
            )
        loss_lpips = torch.zeros((), device=loss_diff.device, dtype=loss_diff.dtype)
        if self.lpips_model is not None and self.lpips_loss_weight > 0.0:
            target_image = image
            if target_image.shape[-2:] != x_hat.shape[-2:]:
                target_image = F.interpolate(
                    target_image,
                    size=x_hat.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            loss_lpips = self.lpips_model(
                x_hat.clamp(-1.0, 1.0),
                target_image.clamp(-1.0, 1.0),
            ).mean()
        # Zero-weight retrieval losses are logged without retaining their large face graph.
        face_grad = torch.is_grad_enabled() and (self.proto_loss_weight > 0 or self.ref_loss_weight > 0)
        with torch.set_grad_enabled(face_grad):
            face_hat = self.cmpc_model.face_subnet(x_hat)
            face_hat = F.normalize(face_hat, dim=1)
            loss_proto = 1.0 - F.cosine_similarity(face_hat, condition_pack["proto_target"], dim=1).mean()
            loss_ref = torch.zeros((), device=loss_diff.device, dtype=loss_diff.dtype)
            if condition_pack["ref_target"] is not None:
                loss_ref = 1.0 - F.cosine_similarity(face_hat, condition_pack["ref_target"], dim=1).mean()
        loss = (
            loss_diff
            + self.proto_loss_weight * loss_proto
            + self.ref_loss_weight * loss_ref
            + self.lpips_loss_weight * loss_lpips
            + identity_weight * loss_identity
        )
        return loss, {
            "loss_diff": loss_diff.detach(),
            "loss_proto": loss_proto.detach(),
            "loss_ref": loss_ref.detach(),
            "loss_lpips": loss_lpips.detach(),
            "loss_identity": loss_identity.detach(),
            "identity_active": identity_active.detach(),
            "identity_weight": torch.as_tensor(identity_weight, device=loss_diff.device),
            "face_keep": condition_pack["face_keep_ratio"].detach(),
        }


def load_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_dataloader(cfg, split, shuffle, drop_last, distributed=False, rank=0, world_size=1):
    dataset = VoiceFaceManifestDataset(
        manifest_file=cfg["data"]["manifest_file"],
        split=split,
        image_size=cfg["data"].get("image_size", 256),
        **audio_dataset_options(cfg["data"]),
    )
    sampler = None
    if distributed:
        sampler = OffsetDistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                           shuffle=shuffle, seed=int(cfg["training"].get("seed", 0)),
                                           drop_last=drop_last)
    worker_options = {}
    if distributed and cfg["data"].get("num_workers", 4) > 0:
        worker_options["multiprocessing_context"] = "spawn"  # NCCL is not fork safe.
    return DataLoader(
        dataset,
        batch_size=cfg["data"].get("batch_size", 4),
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=cfg["data"].get("num_workers", 4),
        drop_last=drop_last,
        **worker_options,
    )


@torch.no_grad()
def evaluate_model(trainer, loader, prototype_bank, device, max_batches=0):
    trainer.eval()
    totals = {
        "loss": 0.0,
        "loss_diff": 0.0,
        "loss_proto": 0.0,
        "loss_ref": 0.0,
        "loss_lpips": 0.0,
        "loss_identity": 0.0,
        "identity_active": 0.0,
        "face_keep": 0.0,
    }
    count = 0
    for batch_idx, batch in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
        loss, loss_log = trainer(batch, prototype_bank)
        totals["loss"] += float(loss.item())
        totals["loss_diff"] += float(loss_log["loss_diff"].item())
        totals["loss_proto"] += float(loss_log["loss_proto"].item())
        totals["loss_ref"] += float(loss_log["loss_ref"].item())
        totals["loss_lpips"] += float(loss_log["loss_lpips"].item())
        totals["loss_identity"] += float(loss_log["loss_identity"].item())
        totals["identity_active"] += float(loss_log["identity_active"].item())
        totals["face_keep"] += float(loss_log["face_keep"].item())
        count += 1
    trainer.train()
    if count == 0:
        return None
    return {key: value / count for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--gpu", type=int, default=None, help="CUDA device index to use. Use -1 for CPU.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training.epochs in the config.")
    parser.add_argument("--local_rank", "--local-rank", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size per process/GPU.")
    parser.add_argument("--output-dir", default=None, help="Override output_dir; use a separate directory per experiment.")
    parser.add_argument(
        "--lpips-loss-weight",
        type=float,
        default=None,
        help="Override training.lpips_loss_weight. 0 disables LPIPS.",
    )
    parser.add_argument(
        "--lpips-net",
        choices=["alex", "vgg", "squeeze"],
        default=None,
        help="Override training.lpips_net.",
    )
    checkpoint_args = parser.add_mutually_exclusive_group()
    checkpoint_args.add_argument(
        "--resume",
        nargs="?",
        const="",
        default=None,
        metavar="CHECKPOINT",
        help="Resume from a checkpoint. Without a value, use output_dir/diffusion_latest.pth.tar.",
    )
    checkpoint_args.add_argument(
        "--init-from", metavar="CHECKPOINT", default=None,
        help="Load model weights only; start a new optimizer, step count and best metric for fine-tuning.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.lpips_loss_weight is not None:
        cfg.setdefault("training", {})["lpips_loss_weight"] = args.lpips_loss_weight
    if args.lpips_net is not None:
        cfg.setdefault("training", {})["lpips_net"] = args.lpips_net
    if args.epochs is not None:
        cfg.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    distributed, rank, world_size, device = setup_distributed(cfg, args)
    try:
        run_training(args, cfg, distributed, rank, world_size, device)
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


def run_training(args, cfg, distributed, rank, world_size, device):
    is_main = rank == 0
    torch.manual_seed(int(cfg["training"].get("seed", 0)))
    intervals = resolve_intervals(cfg, world_size)
    output_dir = Path(cfg.get("output_dir", "outputs/diffusion"))
    if cfg["training"].get("require_fresh_output") and args.resume is None:
        if any(output_dir.glob("diffusion_*.pth.tar")):
            raise FileExistsError("Output already contains checkpoints; use --resume or a new output_dir")
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
    if distributed:
        dist.barrier()
    log_path = output_dir / "training.log"
    logger = create_logger(log_path, is_main=is_main)
    logger.info("Distributed=%s world_size=%d per_rank_batch=%d global_batch=%d effective_intervals=%s",
                distributed, world_size, cfg["data"]["batch_size"], cfg["data"]["batch_size"] * world_size, intervals)
    logger.info("Training script: %s", Path(__file__).resolve())
    logger.info("Configuration:\n%s", pprint.pformat(cfg))
    logger.info("Arguments:\n%s", pprint.pformat(vars(args)))

    paths = cfg.get("paths", {})
    add_sys_path(paths.get("cmpc_experiment_root"))
    add_sys_path(paths.get("voice2visage_root"))
    try:
        from ldm.util import instantiate_from_config
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Could not import Voice2Visage ldm.util.instantiate_from_config") from exc

    vae = instantiate_from_config(cfg["vae"])
    cmpc_model = instantiate_from_config(cfg["cmpc"])
    unet = instantiate_from_config(cfg["unet"])
    if cfg.get("cmpc_checkpoint"):
        if cfg.get("cmpc_strict_load", False):
            logger.info("Strict CMPC checkpoint: %s", load_cmpc_weights(cmpc_model, cfg["cmpc_checkpoint"]))
        else:
            cmpc_ckpt = torch.load(cfg["cmpc_checkpoint"], map_location="cpu")
            cmpc_state = cmpc_ckpt.get("model", cmpc_ckpt)
            cmpc_model.load_state_dict(cmpc_state, strict=False)
            del cmpc_ckpt, cmpc_state
    if cfg["vae"]["params"].get("ckpt_path"):
        vae_ckpt = torch.load(cfg["vae"]["params"]["ckpt_path"], map_location="cpu")
        vae_state = vae_ckpt.get("state_dict", vae_ckpt.get("model", vae_ckpt))
        vae.load_state_dict(vae_state, strict=False)
    for module in (vae, cmpc_model):
        module.eval()
        for param in module.parameters():
            param.requires_grad = False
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
    lpips_loss_weight = float(cfg["training"].get("lpips_loss_weight", 0.0) or 0.0)
    lpips_model = build_lpips_model(cfg["training"])
    identity_model = build_identity_model(cfg["training"])
    identity_warmup_steps = intervals["identity_warmup_steps"]
    identity_warmup_scale(0, identity_warmup_steps)  # Validate even before the first update.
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
        lpips_model=lpips_model,
        lpips_loss_weight=lpips_loss_weight,
        identity_model=identity_model,
        identity_loss_weight=cfg["training"].get("identity_loss_weight", 0.0),
        identity_min_snr=cfg["training"].get("identity_min_snr", 0.0),
    )
    train_split = cfg["data"].get("split", "train")
    eval_split = cfg["data"].get("eval_split")
    dataloader = build_dataloader(cfg, split=train_split, shuffle=True, drop_last=True,
                                 distributed=distributed, rank=rank, world_size=world_size)
    eval_loader = None
    if eval_split and is_main:
        eval_loader = build_dataloader(cfg, split=eval_split, shuffle=False, drop_last=False)
    prototype_bank = torch.load(cfg["prototype_bank"]["path"], map_location="cpu")

    removed = cleanup_legacy_diffusion_checkpoints(output_dir) if is_main else 0
    if removed > 0:
        logger.info("Removed %d legacy diffusion checkpoints from %s", removed, output_dir)

    trainer = trainer.to(device)
    if lpips_model is not None:
        lpips_model.to(device)
    if identity_model is not None:
        identity_model.to(device)
        logger.info("Identity teacher: %s", identity_model.metadata)
    logger.info("Identity: weight=%s warmup_steps=%d min_snr=%s",
                trainer.identity_loss_weight, identity_warmup_steps, trainer.identity_min_snr)
    prototype_bank = prepare_runtime_prototype_bank(prototype_bank, device)
    logger.info("Using device: %s", device)
    logger.info(
        "LPIPS: weight=%.4f net=%s enabled=%s",
        lpips_loss_weight,
        cfg["training"].get("lpips_net", "alex"),
        lpips_model is not None,
    )
    if device.type == "cuda":
        logger.info("CUDA device: %s", torch.cuda.get_device_name(device))
    logger.info(
        "Train data: split=%s samples=%d batch_size=%d workers=%d",
        train_split,
        len(dataloader.dataset),
        cfg["data"].get("batch_size", 4),
        cfg["data"].get("num_workers", 4),
    )
    logger.info("\n" + "=" * 20 + "   Train data   " + "=" * 20)
    logger.info("%s", dataloader.dataset)
    if eval_loader is not None:
        logger.info(
            "Eval data: split=%s samples=%d batch_size=%d workers=%d",
            eval_split,
            len(eval_loader.dataset),
            cfg["data"].get("batch_size", 4),
            cfg["data"].get("num_workers", 4),
        )
        logger.info("\n" + "=" * 20 + "   Eval data   " + "=" * 20)
        logger.info("%s", eval_loader.dataset)
    logger.info(
        "Training schedule config: epochs=%s max_steps=%s log_every=%d eval_every=%d save_every=%d",
        cfg["training"].get("epochs"),
        cfg["training"].get("max_steps", 0),
        cfg["training"]["log_every"],
        cfg["training"].get("eval_every", 0),
        cfg["training"]["save_every"],
    )
    schedule_info = resolve_training_schedule(cfg, dataloader, override_epochs=args.epochs)
    steps_per_epoch = schedule_info["steps_per_epoch"]
    total_epochs = schedule_info["total_epochs"]
    total_steps = schedule_info["total_steps"]
    logger.info(
        "Resolved training schedule: mode=%s epochs=%d steps_per_epoch=%d total_steps=%d",
        schedule_info["mode"],
        total_epochs,
        steps_per_epoch,
        total_steps,
    )
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=cfg["training"]["lr"])
    eval_every = intervals["eval_every"]
    eval_max_batches = cfg["training"].get("eval_max_batches", 0)
    best_loss = float("inf")
    start_step = 0
    initialization = None

    init_from = args.init_from or cfg["training"].get("init_from")
    if args.resume is None and init_from:
        init_path = Path(init_from)
        if init_path.resolve().parent == output_dir.resolve():
            raise ValueError("Fine-tuning must use a different output_dir from the source checkpoint")
        checkpoint = torch.load(init_path, map_location="cpu")
        validate_checkpoint_conditioning(cfg, checkpoint)
        minimum_epochs = int(cfg["training"].get("init_min_completed_epochs", 0))
        if minimum_epochs:
            source_steps = int(checkpoint.get("steps_per_epoch", 0))
            if source_steps <= 0 or int(checkpoint.get("step", -1)) + 1 < minimum_epochs * source_steps:
                raise ValueError("Initialization checkpoint has not completed {} epochs".format(minimum_epochs))
        trainer.load_state_dict(checkpoint["trainer"], strict=True)
        initialization = dict(path=str(init_path.resolve()), source_step=checkpoint.get("step"),
                              source_epoch=checkpoint.get("epoch"))
        logger.info("Initialized weights only: %s; fresh optimizer lr=%g, stage step=0",
                    initialization, cfg["training"]["lr"])
        del checkpoint

    if args.resume is not None:
        resume_path = Path(args.resume) if args.resume else output_dir / "diffusion_latest.pth.tar"
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_path}")
        checkpoint = torch.load(resume_path, map_location="cpu")
        validate_checkpoint_conditioning(cfg, checkpoint)
        validate_resume_layout(checkpoint, cfg, steps_per_epoch, world_size)
        trainer.load_state_dict(checkpoint["trainer"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint.get("step", -1)) + 1
        best_loss = float(checkpoint.get("best_loss", float("inf")))
        initialization = checkpoint.get("initialization")
        previous_identity = checkpoint.get("config", {}).get("training", {})
        for key, default in (("identity_loss_weight", 0.0), ("identity_min_snr", 0.0),
                             ("identity_warmup_steps", 0), ("interval_reference_batch_size", None)):
            if previous_identity.get(key, default) != cfg["training"].get(key, default):
                raise ValueError("Identity objective changed on --resume; use --init-from for a new stage: " + key)
        previous_teacher = checkpoint.get("identity_teacher")
        current_teacher = identity_model.metadata if identity_model is not None else None
        if previous_teacher != current_teacher:
            raise ValueError("Identity teacher changed on --resume; use --init-from for a new stage")

        if best_loss == float("inf"):
            best_path = output_dir / "diffusion_best.pth.tar"
            if best_path.exists():
                best_checkpoint = torch.load(best_path, map_location="cpu")
                best_loss = float(
                    best_checkpoint.get(
                        "best_loss",
                        best_checkpoint.get("monitored_loss", best_checkpoint.get("loss", float("inf"))),
                    )
                )
        logger.info("Checkpoint loaded: %s (next step %d)", resume_path, start_step)
        del checkpoint

    conditioning_protocol = validate_bank_protocol(cfg, prototype_bank, trainer.cmpc_model)
    if conditioning_protocol:
        logger.info("Verified conditioning protocol: %s", conditioning_protocol)

    if start_step >= total_steps:
        logger.info(
            "Checkpoint already reached requested schedule: next_step=%d total_steps=%d epochs=%d",
            start_step,
            total_steps,
            total_epochs,
        )
        return

    parallel_trainer = wrap_distributed(trainer, device) if distributed else trainer
    # Shared initialization is synchronized above; noise/dropout must differ per rank.
    torch.manual_seed(int(cfg["training"].get("seed", 0)) + rank)

    start_epoch = start_step // steps_per_epoch
    start_step_in_epoch = start_step % steps_per_epoch
    if start_step_in_epoch:
        logger.info(
            "Resuming inside epoch %d/%d at step %d/%d. %s",
            start_epoch + 1,
            total_epochs,
            start_step_in_epoch + 1,
            steps_per_epoch,
            "DDP sampler offset restored; RNG state is not restored exactly." if distributed else
            "Shuffled dataloader order is not restored exactly.",
        )

    batch_time = AverageMeter("Time", ":.2f")
    data_time = AverageMeter("Data", ":.2f")
    loss_meter = AverageMeter("Loss", ":.4f")
    diff_meter = AverageMeter("Diff", ":.4f")
    proto_meter = AverageMeter("Proto", ":.4f")
    ref_meter = AverageMeter("Ref", ":.4f")
    lpips_meter = AverageMeter("LPIPS", ":.4f")
    identity_meter = AverageMeter("ID", ":.4f")
    identity_active_meter = AverageMeter("IDActive", ":.2f")
    identity_weight_meter = AverageMeter("IDWeight", ":.5f")
    face_keep_meter = AverageMeter("FaceKeep", ":.2f")
    trainer.train()
    end = time.time()
    save_every = intervals["save_every"]
    snapshot_every = intervals["snapshot_every"]
    current_step = start_step
    last_step = start_step - 1
    while current_step < total_steps:
        if distributed:
            dataloader.sampler.set_epoch(current_step // steps_per_epoch)
            dataloader.sampler.start_index = (current_step % steps_per_epoch) * cfg["data"]["batch_size"]
        for batch in dataloader:
            if current_step >= total_steps:
                break

            step = current_step
            epoch = step // steps_per_epoch
            step_in_epoch = step % steps_per_epoch
            is_last_step = step == total_steps - 1
            is_epoch_end = step_in_epoch == steps_per_epoch - 1

            data_time.update(time.time() - end)
            batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
            loss, loss_log = parallel_trainer(
                batch, prototype_bank, identity_scale=identity_warmup_scale(step, identity_warmup_steps),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainer.parameters(), 1.0)
            optimizer.step()
            metrics = reduce_training_metrics(loss, loss_log)
            batch_time.update(time.time() - end)
            end = time.time()
            last_step = step
            loss_meter.update(metrics["loss"])
            diff_meter.update(metrics["loss_diff"])
            proto_meter.update(metrics["loss_proto"])
            ref_meter.update(metrics["loss_ref"])
            lpips_meter.update(metrics["loss_lpips"])
            identity_meter.update(metrics["loss_identity"])
            identity_active_meter.update(metrics["identity_active"])
            identity_weight_meter.update(metrics["identity_weight"])
            face_keep_meter.update(metrics["face_keep"])
            if step % cfg["training"]["log_every"] == 0 or step == start_step:
                log_meter_line(
                    logger,
                    step,
                    total_steps,
                    epoch,
                    total_epochs,
                    step_in_epoch,
                    steps_per_epoch,
                    [
                        batch_time,
                        data_time,
                        loss_meter,
                        diff_meter,
                        proto_meter,
                        ref_meter,
                        lpips_meter,
                        identity_meter,
                        identity_active_meter,
                        identity_weight_meter,
                        face_keep_meter,
                    ],
                    optimizer.param_groups[0]["lr"],
                )
            eval_stats = None
            if eval_loader is not None and eval_every and (step % eval_every == 0 or is_last_step):
                eval_stats = evaluate_model(
                    trainer,
                    eval_loader,
                    prototype_bank,
                    device,
                    max_batches=eval_max_batches,
                )
                if eval_stats is not None:
                    logger.info(
                        "[eval][%d/%d][epoch %d/%d step %d/%d] loss %.4f | diff %.4f | proto %.4f | ref %.4f | lpips %.4f | id %.4f | id_active %.2f | face_keep %.2f",
                        step + 1,
                        total_steps,
                        epoch + 1,
                        total_epochs,
                        step_in_epoch + 1,
                        steps_per_epoch,
                        eval_stats["loss"],
                        eval_stats["loss_diff"],
                        eval_stats["loss_proto"],
                        eval_stats["loss_ref"],
                        eval_stats["loss_lpips"],
                        eval_stats["loss_identity"],
                        eval_stats["identity_active"],
                        eval_stats["face_keep"],
                    )

            if distributed and eval_split and eval_every and (step % eval_every == 0 or is_last_step):
                # Rank zero evaluates the unwrapped trainer; its identity loss has
                # training=False, so it performs no distributed collectives.
                dist.barrier()

            monitored_loss = metrics["loss"]
            if eval_stats is not None:
                monitored_loss = float(eval_stats["loss"])
            checkpoint_meta = {
                "conditioning_protocol": conditioning_protocol,
                "step": step,
                "epoch": epoch,
                "step_in_epoch": step_in_epoch,
                "steps_per_epoch": steps_per_epoch,
                "total_epochs": total_epochs,
                "total_steps": total_steps,
                "schedule_mode": schedule_info["mode"],
                "initialization": initialization,
                "identity_teacher": identity_model.metadata if identity_model is not None else None,
                "world_size": world_size,
                "per_rank_batch_size": cfg["data"]["batch_size"],
                "global_batch_size": cfg["data"]["batch_size"] * world_size,
                "effective_intervals": intervals,
            }
            # With evaluation enabled, never mix single training batches with eval means.
            comparable_metric = (eval_loader is None or eval_stats is not None)
            if identity_model is not None and step + 1 < identity_warmup_steps:
                comparable_metric = False
            if is_main and comparable_metric and monitored_loss < best_loss:
                best_loss = monitored_loss
                best_ckpt = {
                    **checkpoint_meta,
                    "trainer": trainer.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": cfg,
                    "loss": metrics["loss"],
                    "monitored_loss": monitored_loss,
                    "best_loss": best_loss,
                }
                torch.save(best_ckpt, output_dir / "diffusion_best.pth.tar")
                logger.info("[checkpoint][%d/%d] updated best: loss %.6f", step + 1, total_steps, best_loss)

            should_save_latest = (
                (save_every > 0 and step > 0 and step % save_every == 0)
                or is_epoch_end
                or is_last_step
            )
            should_save_snapshot = snapshot_every > 0 and ((step + 1) % snapshot_every == 0 or is_last_step)
            if is_main and (should_save_latest or should_save_snapshot):
                ckpt = {
                    **checkpoint_meta,
                    "trainer": trainer.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": cfg,
                    "loss": metrics["loss"],
                    "best_loss": best_loss,
                    "monitored_loss": monitored_loss,
                }
                if should_save_latest:
                    torch.save(ckpt, output_dir / "diffusion_latest.pth.tar")
                    logger.info("[checkpoint][%d/%d] saved latest: %s", step + 1, total_steps,
                                output_dir / "diffusion_latest.pth.tar")
                if should_save_snapshot:
                    snapshot_path = output_dir / ("diffusion_snapshot_{:09d}.pth.tar".format(step + 1))
                    torch.save(ckpt, snapshot_path)
                    logger.info("[checkpoint] saved snapshot: %s", snapshot_path)

            current_step += 1
            if is_epoch_end or current_step >= total_steps:
                break

    logger.info(
        "Training finished: completed_steps=%d total_steps=%d epochs=%d",
        last_step + 1,
        total_steps,
        total_epochs,
    )
    if distributed:
        dist.barrier()


if __name__ == "__main__":
    main()
