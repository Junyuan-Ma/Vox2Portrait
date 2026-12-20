"""Single-process-per-device DDP helpers, including PyTorch 1.7 launch support."""
from datetime import timedelta
import itertools
import math
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler


class OffsetDistributedSampler(DistributedSampler):
    """Drop padding duplicates and resume at a shared within-epoch sample offset.

    __len__ retains the full epoch length so scheduling does not change on resume.
    """
    start_index = 0

    def __iter__(self):
        return itertools.islice(super().__iter__(), self.start_index, None)


def setup_distributed(cfg, args):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    local_rank = int(os.environ.get("LOCAL_RANK", str(args.local_rank)))
    requested = cfg.get("device", "cpu")
    use_cuda = str(requested).startswith("cuda") and args.gpu != -1
    if distributed and args.gpu is not None:
        raise ValueError("DDP uses LOCAL_RANK; select cards with CUDA_VISIBLE_DEVICES and omit --gpu")
    if use_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        gpu = local_rank if distributed else (args.gpu if args.gpu is not None else torch.device(requested).index)
        gpu = 0 if gpu is None else gpu
        if not 0 <= gpu < torch.cuda.device_count():
            raise ValueError("Device index outside CUDA_VISIBLE_DEVICES: {}".format(gpu))
        torch.cuda.set_device(gpu)
        device = torch.device("cuda", gpu)
    else:
        device = torch.device("cpu")
    if distributed:
        timeout = int(cfg.get("training", {}).get("distributed_timeout_minutes", 30))
        dist.init_process_group("nccl" if use_cuda else "gloo", init_method="env://",
                                timeout=timedelta(minutes=timeout))
    return distributed, dist.get_rank() if distributed else 0, world_size, device


def wrap_distributed(trainer, device):
    # Old LDM uses custom reentrant activation checkpointing. Do not enable
    # find_unused_parameters; explicitly freeze the optional inactive face branch.
    if trainer.ref_top_k <= 0:
        for name in ("face_proj", "face_rank_embed"):
            module = getattr(trainer.projector, name, None)
            if module is not None:
                for parameter in module.parameters():
                    parameter.requires_grad_(False)
    trainer.distributed_identity = True
    return DistributedDataParallel(
        trainer, device_ids=[device.index] if device.type == "cuda" else None,
        output_device=device.index if device.type == "cuda" else None,
        broadcast_buffers=False, find_unused_parameters=False,
    )


def resolve_intervals(cfg, world_size):
    """Optionally preserve warmup/save sample exposure when global batch changes."""
    training = cfg["training"]
    global_batch = int(cfg["data"]["batch_size"]) * world_size
    reference = training.get("interval_reference_batch_size")
    if global_batch < 1 or (reference is not None and (not math.isfinite(reference) or reference <= 0)):
        raise ValueError("Batch sizes must be positive")
    scale = float(reference) / global_batch if reference is not None else 1.0
    intervals = {}
    for name in ("identity_warmup_steps", "save_every", "snapshot_every", "eval_every"):
        value = int(training.get(name, 0) or 0)
        if value < 0:
            raise ValueError(name + " must be nonnegative")
        intervals[name] = max(1, math.ceil(value * scale)) if value else 0
    return intervals


def validate_resume_layout(checkpoint, cfg, steps_per_epoch, world_size):
    previous_batch = checkpoint.get("global_batch_size")
    if previous_batch is None:
        previous_batch = checkpoint.get("config", {}).get("data", {}).get("batch_size")
    current_batch = int(cfg["data"]["batch_size"]) * world_size
    if previous_batch is not None and previous_batch != current_batch:
        raise ValueError("--resume changes global batch size; preserve it via --batch-size, or use --init-from")
    if checkpoint.get("steps_per_epoch", steps_per_epoch) != steps_per_epoch:
        raise ValueError("--resume changes steps_per_epoch; use --init-from for a new training schedule")


def reduce_training_metrics(loss, logs):
    names = ["loss"] + list(logs)
    values = torch.stack([loss.detach()] + [logs[key].detach() for key in logs]).float()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(values)
        values /= dist.get_world_size()
    return dict(zip(names, values.cpu().tolist()))
