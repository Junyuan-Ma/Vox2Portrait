"""Matched-noise generation of baseline/final finetune; no training or downloads."""
import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PROJECT = Path('/home/mjy/CMPC-main')
DIFF = PROJECT / 'experiments/cmpc/diffusion'
sys.path.insert(0, str(DIFF))
import inference_utils as iu
from conditioning_protocol import state_fingerprint, validate_bank_protocol
from dataset import load_audio, load_image

BASE = DIFF / 'checkpoints/outputs_1120_diffusion_fixed_condition_lpips0.01/diffusion_snapshot_000130840.pth.tar'
FINAL = DIFF / 'checkpoints/outputs_1130_diffusion_fixed_condition_from5epoch_arcface_id0.01_ddp2/diffusion_snapshot_000052337.pth.tar'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(str(temp), str(path))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['base5', 'finetune_final'], required=True)
    args = parser.parse_args()
    out = ROOT / args.model
    out.mkdir(exist_ok=False)
    physical = os.environ['CUDA_VISIBLE_DEVICES']
    query = subprocess.check_output(['nvidia-smi', '-i', physical,
        '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits']).decode().strip()
    used, utilization = [int(v.strip()) for v in query.split(',')]
    if used > 500 or utilization > 5:
        raise RuntimeError('Selected GPU became busy; refusing to occupy it: ' + query)
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checkpoint_path = BASE if args.model == 'base5' else FINAL
    checkpoint_meta = {}
    cfg_path = DIFF / 'config_diffusion_fixed_condition_20261120.yaml'
    cfg = iu.load_config(cfg_path)
    cfg = copy.deepcopy(cfg)
    cfg['vae']['params']['ckpt_path'] = None
    original_load = torch.load

    def tracked_load(path, *a, **kw):
        value = original_load(path, *a, **kw)
        if str(Path(path)) == str(checkpoint_path):
            for key in ['step', 'epoch', 'step_in_epoch', 'steps_per_epoch', 'total_epochs', 'total_steps',
                        'world_size', 'global_batch_size', 'effective_intervals', 'conditioning_protocol',
                        'identity_teacher', 'initialization', 'loss', 'monitored_loss', 'best_loss']:
                checkpoint_meta[key] = value.get(key)
            checkpoint_meta['training_config'] = value['config']['training']
            state = value['trainer']
            checkpoint_meta['trainer_state_tensors'] = len(state)
            checkpoint_meta['state_sha256'] = {}
            for prefix in ['cmpc_model.', 'vae.', 'unet.', 'projector.']:
                group = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
                checkpoint_meta['state_sha256'][prefix[:-1]] = state_fingerprint(group)
            assert value['step'] + 1 == (130840 if args.model == 'base5' else 52337)
        return value

    inherited_load_state = iu.DiffusionTrainer.load_state_dict

    def strict_state(self, state, strict=True):
        return inherited_load_state(self, state, strict=True)

    print('Loading', args.model, 'on physical GPU', physical, flush=True)
    with patch.object(torch, 'load', tracked_load), patch.object(iu.DiffusionTrainer, 'load_state_dict', strict_state):
        trainer = iu.load_diffusion_trainer(cfg, checkpoint_path=checkpoint_path,
                                          device='cuda:0', load_base_weights=False)
    trainer.eval()
    for p in trainer.parameters():
        p.requires_grad_(False)
    write(out / 'checkpoint_metadata.json', checkpoint_meta)
    bank = original_load(cfg['prototype_bank']['path'], map_location='cpu')
    bank_check = validate_bank_protocol(cfg, bank, trainer.cmpc_model, check_training_manifest=True)
    bank = iu.prepare_runtime_prototype_bank(bank, 'cuda:0')
    source_sampler = DIFF / 'diagnostics/face_diversity_20261118/controlled_audio_test.py'
    spec = importlib.util.spec_from_file_location('explicit_ddim', str(source_sampler))
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    cases = json.loads((ROOT / 'cases.json').read_text())
    noises = {}
    for seed in [1701, 2903]:
        generator = torch.Generator(); generator.manual_seed(seed)
        noises[seed] = torch.randn((1, 3, 64, 64), generator=generator).cuda()
    import lpips
    lpips_model = lpips.LPIPS(net='alex').cuda().eval()
    for p in lpips_model.parameters():
        p.requires_grad_(False)
    records = []
    conditions = []
    raw_voice = []
    timings = []
    first_cond = None
    for start in range(0, len(cases), 4):
        selected = cases[start:start + 4]
        assert len({r['seed'] for r in selected}) == 1
        audio = torch.stack([load_audio(r['audio_path'], preprocessing='cmpc_zscore_v1',
                                        num_mels=128, num_frames=512) for r in selected]).cuda()
        assert tuple(audio.shape) == (4, 128, 512)
        assert float(audio.mean((1, 2)).abs().max()) < 1e-5
        raw_voice.append(trainer.cmpc_model.voice_subnet(audio).cpu().numpy())
        cond = trainer.build_condition(audio, bank, apply_face_dropout=False)
        conditions.append(cond.cpu().numpy())
        assert tuple(cond.shape) == (4, 9, 640)
        initial = noises[selected[0]['seed']].repeat(4, 1, 1, 1)
        if first_cond is None:
            first_cond = cond.clone()
            probe = legacy.sample_with_initial(trainer, cond, initial, steps=3)
            with patch('torch.randn', return_value=initial.clone()):
                official = iu.sample_ddim(trainer, cond, tuple(initial.shape), num_steps=3, eta=0.)
            parity = float((probe - official).abs().max())
            assert parity < 1e-6, parity
            repeated = legacy.sample_with_initial(trainer, cond, initial, steps=3)
            assert torch.equal(probe, repeated)
            write(out / 'sampler_verification.json', dict(production_3step_max_error=parity,
                  repeat_3step_max_error=float((probe - repeated).abs().max()), strict_state_load=True,
                  bank_verification=bank_check, shape=list(cond.shape), teacher_inputs_are_generation_conditions=False))
        t = time.monotonic()
        latent = legacy.sample_with_initial(trainer, cond, initial, steps=100)
        decoded = trainer.vae.decode(latent / trainer.latent_scale_factor)
        if isinstance(decoded, (tuple, list)):
            decoded = decoded[0]
        assert bool(torch.isfinite(decoded).all())
        # GT is used only AFTER generation for paired perceptual measurements.
        reference = torch.stack([load_image(r['reference_path'], 256) for r in selected]).cuda()
        distances = lpips_model(decoded.clamp(-1, 1), reference).reshape(-1).cpu().tolist()
        torch.cuda.synchronize()
        timings.append(time.monotonic() - t)
        for j, row in enumerate(selected):
            path = out / 'images' / ('%04d_%s_seed%d.png' % (row['case_index'], row['identity_id'], row['seed']))
            iu.save_image(decoded[j], path)
            record = dict(row, generated_path=str(path), lpips_to_gt=distances[j],
                          raw_output_clipped_fraction=float((decoded[j].abs() > 1).float().mean()),
                          initial_noise_sha256=hashlib.sha256(initial[j:j+1].cpu().numpy().tobytes()).hexdigest())
            records.append(record)
        write(out / 'progress.json', dict(completed=len(records), total=len(cases), last_batch_seconds=timings[-1],
              mean_batch_seconds=float(np.mean(timings)), physical_gpu=physical,
              peak_allocated_MiB=torch.cuda.max_memory_allocated() / 1048576))
        with (out / 'records.jsonl').open('a') as stream:
            for r in records[-4:]:
                stream.write(json.dumps(r, ensure_ascii=False) + '\n')
        print(args.model, len(records), '/', len(cases), 'batch seconds', round(timings[-1], 2), flush=True)
    with (out / 'generated_manifest.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    np.savez_compressed(str(out / 'conditions.npz'), conditions=np.concatenate(conditions), raw_voice=np.concatenate(raw_voice))
    checkpoint_sha = sha(checkpoint_path)
    if args.model == 'base5':
        assert checkpoint_sha == 'dab7a74361e8b4715d804f1a7b9f19754cefaff00cf2569082cd18ad99bca303'
    write(out / 'generation.json', dict(checkpoint=str(checkpoint_path), checkpoint_sha256=checkpoint_sha,
          cases=len(records), precision='FP32, TF32 disabled', ddim_steps=100, eta=0,
          initial_noise_shared_per_seed=True, sample_selection_sha256=sha(ROOT / 'cases.json'),
          bank_sha256=sha(cfg['prototype_bank']['path']), config_source=str(cfg_path),
          config_source_sha256=sha(cfg_path), script_sha256=sha(__file__), sampler_source_sha256=sha(source_sampler),
          physical_gpu=physical, max_allocated_MiB=torch.cuda.max_memory_allocated() / 1048576,
          mean_batch_seconds=float(np.mean(timings)), torch_version=torch.__version__, finished=True))
    print('Generation complete', args.model, len(records), flush=True)


if __name__ == '__main__':
    main()
