"""Frozen Inception features from existing image files only. Resumable per batch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
sys.path.append('/home/mjy/miniconda3/envs/voice2visage_new/lib/python3.8/site-packages')
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def dump(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def image_input(row):
    path = Path(row['path'])
    digest = sha(path)
    if row.get('expected_sha256'):
        assert digest == row['expected_sha256'], ('Image changed since generation', path)
    with Image.open(path) as im:
        im.load()
        native = list(im.size)
        assert im.width == im.height, path
        rgb = np.array(im.convert('RGB').resize((256, 256), Image.Resampling.LANCZOS), copy=True)
    metadata = dict(row, file_sha256=digest, native_size=native,
        scored_rgb256_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
    return rgb, metadata


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpus', type=int, nargs='+', default=[4, 5])
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--memory-fraction', type=float, default=.18)
    args = p.parse_args()
    protocol = json.loads((HERE/'protocol.json').read_text())
    assert sha(HERE/'inventory.json') == protocol['inventory_sha256']
    assert sha(protocol['frozen_weights']) == protocol['frozen_weights_sha256']
    inventory = json.loads((HERE/'inventory.json').read_text())
    signature = sha(HERE/'protocol.json')
    feature_dir = HERE/'features'; feature_dir.mkdir(exist_ok=True)
    gpu_lock = None
    gpu = None
    # Coordinate with all existing local voice/geometry workflows; do not stop any job.
    observed = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
        '--format=csv,noheader,nounits'], text=True)
    free = {int(k):int(v) for k,v in (line.split(',') for line in observed.strip().splitlines())}
    for candidate in args.gpus:
        if free.get(candidate, 0) < 12000:
            continue
        handle = Path('/home/mjy/new_method/shape100_probes/runs/gpu_%d.lock' % candidate).open('a+')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close(); continue
        gpu = candidate; gpu_lock = handle; break
    if gpu is None:
        raise RuntimeError('No eligible GPU with free memory and an available shared workflow lock')
    try:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
        assert torch.cuda.is_available()
        torch.set_num_threads(4)
        torch.manual_seed(20261218)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
        model = FeatureExtractorInceptionV3('inception-v3-compat', ['2048'],
            feature_extractor_weights_path=protocol['frozen_weights']).eval().to('cuda:0')
        runtime = dict(started_utc=datetime.now(timezone.utc).isoformat(), physical_gpu=gpu,
            batch_size=args.batch_size, memory_fraction=args.memory_fraction, torch=torch.__version__,
            numpy=np.__version__, precision='FP32; no AMP; TF32 disabled',
            protocol_sha256=signature, script_sha256=sha(__file__), command=sys.argv,
            scope='Frozen evaluation feature extraction only; no portrait generation or training')
        dump(HERE/'extraction_runtime.json', runtime)
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=args.workers) as pool, torch.inference_mode():
            for method, rows in inventory.items():
                target = feature_dir/(method+'.npy')
                state_path = feature_dir/(method+'.progress.json')
                meta_path = feature_dir/(method+'.images.jsonl')
                start = 0
                if state_path.exists():
                    state = json.loads(state_path.read_text())
                    assert state['protocol_sha256'] == signature
                    start = state['completed']
                    assert target.exists() and meta_path.exists()
                    # Remove only uncommitted metadata following a previous interrupted batch.
                    lines = meta_path.read_text().splitlines()
                    assert len(lines) >= start
                    if len(lines) != start:
                        meta_path.write_text('\n'.join(lines[:start])+'\n')
                    features = np.lib.format.open_memmap(target, mode='r+')
                    assert features.shape == (len(rows),2048) and features.dtype == np.float32
                else:
                    assert not target.exists() and not meta_path.exists(), method
                    features = np.lib.format.open_memmap(target, mode='w+', dtype=np.float32, shape=(len(rows),2048))
                    meta_path.touch()
                if start == len(rows):
                    print('CACHED',method,start,flush=True); continue
                method_started = time.monotonic()
                with meta_path.open('a') as mf:
                    for offset in range(start,len(rows),args.batch_size):
                        items = list(pool.map(image_input,rows[offset:offset+args.batch_size]))
                        batch = torch.from_numpy(np.stack([v[0] for v in items])).permute(0,3,1,2).contiguous().to('cuda:0')
                        values = model(batch)[0].cpu().numpy()
                        assert values.shape == (len(items),2048) and np.isfinite(values).all()
                        if start == 0 and offset == 0:
                            repeated = model(batch)[0].cpu().numpy()
                            error = float(np.max(np.abs(values-repeated)))
                            assert error <= 1e-5, error
                            dump(feature_dir/(method+'.repeat_check.json'),dict(max_abs_error=error, samples=len(items)))
                        end = offset+len(items)
                        features[offset:end] = values; features.flush()
                        for _,metadata in items:
                            mf.write(json.dumps(metadata,ensure_ascii=False)+'\n')
                        mf.flush()
                        dump(state_path,dict(protocol_sha256=signature,completed=end,expected=len(rows),
                            complete=end==len(rows),feature_shape=list(features.shape),
                            elapsed_seconds=time.monotonic()-method_started))
                        if offset == start or end % 512 == 0 or end == len(rows):
                            print('FEATURES',method,end,'/',len(rows),'elapsed_s',round(time.monotonic()-started,1),
                                'peak_allocated_mib',round(torch.cuda.max_memory_allocated()/2**20,1),flush=True)
                assert np.isfinite(features).all()
                dump(feature_dir/(method+'.done.json'),dict(protocol_sha256=signature,rows=len(rows),
                    feature_sha256=sha(target),metadata_sha256=sha(meta_path),source_images_unchanged=True))
        runtime.update(completed_utc=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=time.monotonic()-started,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        dump(HERE/'extraction_complete.json',runtime)
        print('EXTRACTION_COMPLETE',runtime['elapsed_seconds'],flush=True)
    finally:
        if gpu_lock is not None:
            fcntl.flock(gpu_lock,fcntl.LOCK_UN);gpu_lock.close()


if __name__ == '__main__':
    main()
