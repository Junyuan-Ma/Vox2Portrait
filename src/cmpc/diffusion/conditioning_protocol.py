"""Versioned CMPC input/bank provenance; legacy experiments remain explicit."""
import hashlib
import json
from pathlib import Path

import torch


AUDIO_PREPROCESSING = "cmpc_zscore_v1"
FACE_PREPROCESSING = "rgb_pil_resize224_minus1_plus1_v1"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_state_keys(state):
    result = {}
    for name, tensor in state.items():
        key = name[7:] if name.startswith("module.") else name
        if key in result:
            raise ValueError("Duplicate normalized checkpoint key: " + key)
        result[key] = tensor
    return result


def state_fingerprint(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def load_cmpc_weights(model, path, strict=True):
    if not path:
        raise ValueError("An explicit CMPC checkpoint is required; random bank construction is forbidden")
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError("CMPC checkpoint must be an existing file: " + str(path))
    checkpoint = torch.load(str(path), map_location="cpu")
    state = normalize_state_keys(checkpoint.get("model", checkpoint))
    incompatible = model.load_state_dict(state, strict=strict)
    return {"checkpoint_path": str(path), "checkpoint_sha256": sha256_file(path),
            "cmpc_state_sha256": state_fingerprint(model.state_dict()),
            "strict_load": strict, "state_tensors": len(model.state_dict()),
            "missing_keys": list(incompatible.missing_keys),
            "unexpected_keys": list(incompatible.unexpected_keys)}


def validate_bank_protocol(cfg, bank, cmpc_model, check_training_manifest=True):
    """Check the *loaded* encoder, including weights restored from a trainer."""
    if not cfg.get("prototype_bank", {}).get("require_verified", False):
        return None
    metadata = bank.get("metadata", {})
    verification = bank.get("verification", {})
    if metadata.get("schema") != "cmpc_face_bank_v2" or not verification.get("passed"):
        raise ValueError("New experiment requires a verified v2 bank; legacy/unverified bank rejected")
    if cfg["data"].get("audio_preprocessing", "none") != metadata.get("audio_preprocessing"):
        raise ValueError("Audio preprocessing does not match the verified bank protocol")
    if check_training_manifest and sha256_file(cfg["data"]["manifest_file"]) != metadata.get("manifest_sha256"):
        raise ValueError("Manifest changed since bank construction")
    if check_training_manifest and cfg["data"].get("split", "train") != bank.get("split"):
        raise ValueError("Training split does not match the bank split")
    if metadata.get("face_preprocessing") != FACE_PREPROCESSING:
        raise ValueError("Unsupported bank face preprocessing")
    actual = state_fingerprint(cmpc_model.state_dict())
    if actual != metadata.get("cmpc_state_sha256"):
        raise ValueError("Actual loaded CMPC weights do not match the bank; check init/resume overrides")
    return {"passed": True, "cmpc_state_sha256": actual,
            "audio_preprocessing": metadata["audio_preprocessing"],
            "manifest_sha256": metadata["manifest_sha256"],
            "bank_rows": len(bank["face_memory"])}


def validate_checkpoint_conditioning(cfg, checkpoint):
    required = cfg.get("prototype_bank", {}).get("require_verified", False)
    saved_verified = (checkpoint.get("conditioning_protocol") or {}).get("passed", False)
    if not required and saved_verified:
        raise ValueError("Corrected checkpoint requires its corrected conditioning config; legacy config rejected")
    if not required:
        return
    current = cfg["data"].get("audio_preprocessing", "none")
    previous = checkpoint.get("config", {}).get("data", {}).get("audio_preprocessing", "none")
    if previous != current or not saved_verified:
        raise ValueError("Checkpoint was not trained with the corrected verified conditioning protocol")
