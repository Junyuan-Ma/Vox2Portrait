"""Frozen, differentiable ArcFace teacher, compatible with PyTorch 1.7.

The portable weights are prepared once from the local InsightFace ONNX model.
ONNX Runtime is used for conversion verification only, never in the loss graph.
"""
import math
from collections import Counter
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F


ARCFACE_FORMAT = "cmpc_arcface_onnx_torch_v1"


class FrozenArcFace(nn.Module):
    """Execute the six operator types in the verified buffalo_l R50 graph."""

    def __init__(self, payload):
        super().__init__()
        if payload.get("format") != ARCFACE_FORMAT:
            raise ValueError("Unsupported ArcFace teacher format; run prepare_arcface_teacher.py")
        self.nodes = payload["nodes"]
        self.input_name = payload["input_name"]
        self.output_name = payload["output_name"]
        self.metadata = payload["metadata"]
        self.weight_names = {}
        for index, (name, tensor) in enumerate(payload["weights"].items()):
            buffer_name = "weight_{}".format(index)
            self.register_buffer(buffer_name, tensor.detach().float())
            self.weight_names[name] = buffer_name
        self.use_counts = Counter(name for node in self.nodes for name in node["inputs"])
        self.use_counts[self.output_name] += 1
        self.eval()

    def forward(self, x):
        values = {name: getattr(self, key) for name, key in self.weight_names.items()}
        values[self.input_name] = x.float()
        remaining = self.use_counts.copy()
        for node in self.nodes:
            inputs = [values[name] for name in node["inputs"]]
            attrs, op = node["attrs"], node["op"]
            if op == "Conv":
                pads = attrs.get("pads", [0, 0, 0, 0])
                y = F.conv2d(inputs[0], inputs[1], inputs[2] if len(inputs) == 3 else None,
                             stride=attrs.get("strides", [1, 1]), padding=pads[:2],
                             dilation=attrs.get("dilations", [1, 1]), groups=attrs.get("group", 1))
            elif op == "BatchNormalization":
                y = F.batch_norm(inputs[0], inputs[3], inputs[4], inputs[1], inputs[2],
                                 training=False, eps=attrs.get("epsilon", 1e-5))
            elif op == "PRelu":
                y = F.prelu(inputs[0], inputs[1].reshape(-1))
            elif op == "Add":
                y = inputs[0] + inputs[1]
            elif op == "Flatten":
                y = inputs[0].flatten(1)
            elif op == "Gemm":
                y = F.linear(inputs[0], inputs[1], inputs[2])
            else:
                raise ValueError("Unsupported ArcFace operator: " + op)
            values[node["output"]] = y
            for name in node["inputs"]:
                remaining[name] -= 1
                if remaining[name] == 0:
                    del values[name]
        return values[self.output_name]


def build_identity_model(training_cfg):
    weight = float(training_cfg.get("identity_loss_weight", 0.0))
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("training.identity_loss_weight must be finite and nonnegative")
    if weight == 0:
        return None
    path = Path(training_cfg["identity_teacher_path"])
    if not path.is_file():
        raise FileNotFoundError("ArcFace teacher missing: {}. Run prepare_arcface_teacher.py first.".format(path))
    teacher = FrozenArcFace(torch.load(str(path), map_location="cpu"))
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    return teacher.eval()


def identity_warmup_scale(step, warmup_steps):
    if warmup_steps < 0:
        raise ValueError("training.identity_warmup_steps must be >= 0")
    return min(1.0, (step + 1) / float(warmup_steps)) if warmup_steps else 1.0


def arcface_identity_loss(teacher, prediction, reference, snr, min_snr, distributed=False):
    """Cosine distance to the paired GT; only the predicted branch has gradients.

    Images are existing RGB face crops in [-1,1]. Both branches use identical
    bilinear resize to 112, without detection, channel swap, or NumPy conversion.
    This fixed-crop training protocol does not perform five-landmark alignment.
    """
    active = snr >= min_snr
    active_fraction = active.float().mean()
    # DDP averages gradients across ranks. Scale local sums so the result equals
    # a single mean over all eligible samples, including ranks with zero samples.
    global_count = active.sum().to(dtype=prediction.dtype)
    world_size = 1
    if distributed:
        dist.all_reduce(global_count)
        world_size = dist.get_world_size()
    if not active.any():
        return prediction.sum() * 0.0, active_fraction
    predicted_input = F.interpolate(prediction[active].clamp(-1, 1), (112, 112),
                                    mode="bilinear", align_corners=False)
    reference_input = F.interpolate(reference[active].detach().clamp(-1, 1), (112, 112),
                                    mode="bilinear", align_corners=False)
    teacher.eval()
    with torch.no_grad():
        target = teacher(reference_input)
    predicted = teacher(predicted_input)
    distance = 1.0 - F.cosine_similarity(predicted, target, dim=1, eps=1e-6)
    return distance.sum() * world_size / global_count.clamp_min(1), active_fraction
