from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from .dataset import VoiceFaceManifestDataset, audio_dataset_options
    from .conditioning_protocol import validate_bank_protocol
    from .inference_utils import (
        add_sys_path,
        load_config,
        load_diffusion_trainer,
        prepare_runtime_prototype_bank,
        resolve_existing_path,
        sample_ddim,
        save_image,
        select_latest_checkpoint,
        write_json,
    )
except ImportError:  # pragma: no cover
    from dataset import VoiceFaceManifestDataset, audio_dataset_options
    from conditioning_protocol import validate_bank_protocol
    from inference_utils import (
        add_sys_path,
        load_config,
        load_diffusion_trainer,
        prepare_runtime_prototype_bank,
        resolve_existing_path,
        sample_ddim,
        save_image,
        select_latest_checkpoint,
        write_json,
    )

DEFAULT_STAGE2_CKPT = "/home/mjy/CMPC-main/experiments/cmpc/diffusion/outputs_2/diffusion_step_000111000.pth.tar"


def parse_args():
    parser = argparse.ArgumentParser(description="Generate faces from VoxCeleb2 test audio.")
    parser.add_argument("cfg", nargs="?", default="config_diffusion.yaml")
    parser.add_argument("--stage2_ckpt", default=DEFAULT_STAGE2_CKPT, help="Diffusion checkpoint file or directory.")
    parser.add_argument("--output_dir", required=True, help="Directory to store generated images and manifest.")
    parser.add_argument("--split", default="test", choices=["train", "eval", "test"])
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--sample_steps", type=int, default=100)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index to use.")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def choose_device(args):
    if args.cpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device(f"cuda:{args.gpu}")
    return torch.device("cpu")


def latent_shape_from_vae(trainer, image_batch):
    encoded = trainer.vae.encode(image_batch[:1])
    if hasattr(encoded, "sample"):
        encoded = encoded.sample()
    return tuple(encoded.shape[1:])


def infer_condition(trainer, audio, prototype_bank):
    return trainer.build_condition(audio, prototype_bank, apply_face_dropout=False)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg_path = resolve_existing_path(args.cfg, Path.cwd(), Path(__file__).resolve().parent)
    cfg = load_config(cfg_path)
    add_sys_path(cfg.get("paths", {}).get("cmpc_experiment_root"))
    add_sys_path(cfg.get("paths", {}).get("voice2visage_root"))

    stage2_ckpt = select_latest_checkpoint(args.stage2_ckpt)
    device = choose_device(args)
    trainer = load_diffusion_trainer(cfg, checkpoint_path=stage2_ckpt, device=device, load_base_weights=True)
    prototype_bank = torch.load(cfg["prototype_bank"]["path"], map_location="cpu")
    validate_bank_protocol(cfg, prototype_bank, trainer.cmpc_model, check_training_manifest=False)
    prototype_bank = prepare_runtime_prototype_bank(prototype_bank, device)

    dataset = VoiceFaceManifestDataset(
        manifest_file=cfg["data"]["manifest_file"],
        split=args.split,
        image_size=cfg["data"].get("image_size", 256),
        **audio_dataset_options(cfg["data"]),
    )
    if args.max_samples:
        dataset.df = dataset.df.iloc[: args.max_samples].reset_index(drop=True)
    if len(dataset) == 0:
        raise RuntimeError(f"Empty split selected: {args.split}")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    output_dir = Path(args.output_dir)
    image_dir = output_dir / "generated"
    image_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    latent_shape = None
    image_size = int(cfg["data"].get("image_size", 256))

    with torch.no_grad():
        for batch in tqdm(loader, desc="generate", unit="batch"):
            audio = batch["audio"].to(device)
            image = batch["image"].to(device)
            if latent_shape is None:
                latent_shape = latent_shape_from_vae(trainer, image)
            cond = infer_condition(trainer, audio, prototype_bank)
            latent = sample_ddim(
                trainer,
                cond,
                (audio.shape[0],) + latent_shape,
                num_steps=args.sample_steps,
                eta=args.eta,
            )
            decoded = trainer.vae.decode(latent / trainer.latent_scale_factor)
            if isinstance(decoded, (tuple, list)):
                decoded = decoded[0]
            decoded = decoded.clamp(-1.0, 1.0)
            if decoded.shape[-1] != image_size or decoded.shape[-2] != image_size:
                decoded = F.interpolate(decoded, size=(image_size, image_size), mode="bilinear", align_corners=False)

            for i in range(decoded.shape[0]):
                identity_id = str(batch["identity_id"][i])
                sample_idx = int(batch["sample_index"][i])
                rel_path = Path(args.split) / identity_id / f"{sample_idx:06d}.png"
                generated_path = image_dir / rel_path
                save_image(decoded[i], generated_path)
                manifest_rows.append(
                    {
                        "split": args.split,
                        "identity_id": identity_id,
                        "source_video": str(batch["source_video"][i]),
                        "audio_path": str(batch["audio_path"][i]),
                        "reference_path": str(batch["frame_path"][i]),
                        "generated_path": str(generated_path),
                        "sample_index": sample_idx,
                    }
                )

    manifest_path = output_dir / "generated_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "split",
                "identity_id",
                "source_video",
                "audio_path",
                "reference_path",
                "generated_path",
                "sample_index",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    summary = {
        "cfg": str(cfg_path),
        "stage2_ckpt": str(stage2_ckpt),
        "split": args.split,
        "num_samples": len(manifest_rows),
        "sample_steps": args.sample_steps,
        "eta": args.eta,
        "output_dir": str(output_dir),
        "manifest_path": str(manifest_path),
    }
    write_json(output_dir / "summary.json", summary)
    print(f"saved {len(manifest_rows)} samples to {output_dir}")
    print(f"manifest: {manifest_path}")
    print(f"checkpoint: {stage2_ckpt}")


if __name__ == "__main__":
    main()
