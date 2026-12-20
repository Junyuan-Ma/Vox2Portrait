import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
# Load Torch's Conda C++ runtime before pandas/pyarrow, as train_diffusion does.
# Otherwise standalone preflight can bind the older system libstdc++ first.
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class CorruptSampleError(RuntimeError):
    """An input could not be loaded; retain its manifest row and file paths."""


def _has_optional_path(value):
    # Match the CSV missing-value strings that pandas normally turns into NaN;
    # the streaming preflight reader supplies strings instead of pandas scalars.
    missing = {"", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN",
               "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA",
               "NULL", "NaN", "None", "n/a", "nan", "null"}
    return isinstance(value, str) and value not in missing


def load_image(path, image_size=256):
    with Image.open(path) as source:
        source.load()  # Force decoding here, while the source file is open.
        image = source.convert("RGB").resize((image_size, image_size))
    image = np.asarray(image).astype(np.float32) / 127.5 - 1.0
    image = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(image)


def load_audio(path, preprocessing="none", num_mels=128, num_frames=512):
    if preprocessing not in ("none", "cmpc_zscore_v1"):
        raise ValueError("Unknown audio preprocessing: " + str(preprocessing))
    suffix = Path(path).suffix.lower()
    if suffix == ".npy":
        audio = np.load(path, allow_pickle=False)
        if audio.ndim == 2 and audio.shape[0] < audio.shape[1]:
            audio = audio.T
        audio = torch.from_numpy(audio.astype(np.float32))
    elif suffix == ".pt":
        audio = torch.load(path, map_location="cpu")
        if torch.is_tensor(audio):
            audio = audio.float()
        else:
            audio = torch.tensor(audio, dtype=torch.float32)
    else:
        raise ValueError(f"Unsupported audio feature file: {path}")
    if audio.numel() == 0 or not bool(torch.isfinite(audio).all()):
        raise ValueError(f"Empty or non-finite audio features: {path}")
    if preprocessing == "cmpc_zscore_v1":
        # Exactly match dataloader_transformer.load_audio_feature, including
        # population std, padding/cropping BEFORE normalization, and float32.
        array = np.asarray(audio.cpu().numpy(), dtype=np.float32)
        if array.ndim == 3 and array.shape[0] == 1:
            array = array[0]
        if array.ndim != 2:
            raise ValueError("Expected 2D fbank, got {} from {}".format(array.shape, path))
        if array.shape[0] != num_mels and array.shape[1] == num_mels:
            array = array.T
        if array.shape[0] != num_mels:
            raise ValueError("Expected {} mel bins, got {} from {}".format(num_mels, array.shape, path))
        if array.shape[1] < num_frames:
            array = np.pad(array, ((0, 0), (0, num_frames - array.shape[1])), mode="constant")
        elif array.shape[1] > num_frames:
            left = max(0, (array.shape[1] - num_frames) // 2)
            array = array[:, left:left + num_frames]
        mean, std = float(array.mean()), float(array.std())
        if std < 1e-6:
            std = 1.0
        array = ((array - mean) / std).astype(np.float32)
        if not np.isfinite(array).all():
            raise ValueError("Non-finite standardized audio: " + str(path))
        audio = torch.from_numpy(array)
    return audio


def audio_dataset_options(data_cfg):
    """Explicit opt-in preserves historical checkpoint input distributions."""
    return dict(audio_preprocessing=data_cfg.get("audio_preprocessing", "none"),
                audio_num_mels=int(data_cfg.get("audio_num_mels", 128)),
                audio_num_frames=int(data_cfg.get("audio_num_frames", 512)))


def load_manifest_sample(row, index, image_size=256, audio_key="audio_path",
                         frame_key="frame_path", mask_key="mask_path",
                         emotion_key="emotion_path", source_index=None,
                         audio_preprocessing="none", audio_num_mels=128, audio_num_frames=512):
    """Shared by runtime loading and the offline manifest validator.

    Do not substitute another identity, return zero tensors, or skip locally in
    DDP. Those actions silently change the training target or synchronization.
    """
    try:
        sample = {
            "image": load_image(row[frame_key], image_size),
            "audio": load_audio(row[audio_key], preprocessing=audio_preprocessing,
                                num_mels=audio_num_mels, num_frames=audio_num_frames),
            "identity_id": str(row["identity_id"]),
            "split": row["split"] if isinstance(row.get("split"), str) else None,
            "source_video": row.get("source_video", "") if isinstance(row.get("source_video", ""), str) else "",
            "frame_path": row[frame_key],
            "audio_path": row[audio_key],
            "sample_index": int(index),
        }
        if _has_optional_path(row.get(mask_key)):
            sample["mask"] = torch.load(row[mask_key], map_location="cpu")
        if _has_optional_path(row.get(emotion_key)):
            emotion = np.load(row[emotion_key], allow_pickle=False).astype(np.float32)
            if emotion.size == 0 or not np.isfinite(emotion).all():
                raise ValueError("Empty or non-finite emotion features")
            sample["emotion"] = torch.from_numpy(emotion)
        return sample
    except Exception as exc:
        raise CorruptSampleError(
            f"Cannot load manifest row {index if source_index is None else source_index} "
            f"(dataset index {index}): identity={row.get('identity_id')!r}, "
            f"image={row.get(frame_key)!r}, audio={row.get(audio_key)!r}, "
            f"mask={row.get(mask_key)!r}, emotion={row.get(emotion_key)!r}; "
            f"{type(exc).__name__}: {exc}"
        ) from exc


class VoiceFaceManifestDataset(Dataset):
    def __init__(
        self,
        manifest_file,
        split=None,
        image_size=256,
        audio_key="audio_path",
        frame_key="frame_path",
        mask_key="mask_path",
        emotion_key="emotion_path",
        audio_preprocessing="none",
        audio_num_mels=128,
        audio_num_frames=512,
    ):
        self.manifest_file = str(manifest_file)
        df = pd.read_csv(self.manifest_file)
        if split is not None and "split" in df.columns:
            df = df[df["split"] == split]
        self.source_indices = df.index.tolist()
        self.df = df.reset_index(drop=True)
        self.image_size = image_size
        self.audio_key = audio_key
        self.frame_key = frame_key
        self.mask_key = mask_key
        self.emotion_key = emotion_key
        self.audio_preprocessing = audio_preprocessing
        self.audio_num_mels = audio_num_mels
        self.audio_num_frames = audio_num_frames
        if audio_preprocessing not in ("none", "cmpc_zscore_v1"):
            raise ValueError("Unknown audio preprocessing: " + str(audio_preprocessing))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        return load_manifest_sample(row, index, self.image_size, self.audio_key,
                                    self.frame_key, self.mask_key, self.emotion_key,
                                    source_index=self.source_indices[index],
                                    audio_preprocessing=self.audio_preprocessing,
                                    audio_num_mels=self.audio_num_mels,
                                    audio_num_frames=self.audio_num_frames)


def write_manifest(rows, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No rows to write.")
    fieldnames = list(rows[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
