"""Bounded CPU audit of native fbank provenance. Does not run a generator."""
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import wave

import numpy as np
import torch
import torchaudio

HERE = Path(__file__).resolve().parent
WORK = Path('/home/mjy/work_log/baseline_evaluation_20261207')
SOURCE = Path('/home/mjy/CMPC-main/experiments/cmpc/prepare_voxceleb2_mp4_transformer.py')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    torch.set_num_threads(2)
    wanted = {'load_audio_waveform','resample_waveform','build_fbank','crop_fbank_around_time'}
    tree = ast.parse(SOURCE.read_text())
    functions = ast.Module(body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in wanted], type_ignores=[])
    namespace = dict(torch=torch,torchaudio=torchaudio,shutil=shutil,subprocess=subprocess,
        tempfile=tempfile,os=os,Path=Path)
    exec(compile(functions,str(SOURCE),'exec'),namespace)
    with (WORK/'test_manifest.csv').open() as f:
        canonical = list(csv.DictReader(f))
    with (HERE/'audio_window_audit.csv').open() as f:
        support = list(csv.DictReader(f))
    categories = {'short_lt3s':[], 'short_3to5_135s':[], 'full_end_shifted':[], 'full_other':[]}
    for r in support:
        n = int(r['decoded_samples'])
        if n < 48000:
            category='short_lt3s'
        elif int(r['legacy_valid_frames']) < 512:
            category='short_3to5_135s'
        elif abs(float(r['start_delta_ms'])) > 5:
            category='full_end_shifted'
        else:
            category='full_other'
        categories[category].append(int(r['sample_index']))
    rng = random.Random(20261218)
    chosen=[]
    for category,indices in categories.items():
        for index in rng.sample(indices,min(8,len(indices))):
            chosen.append((category,index))
    records=[]
    for category,index in chosen:
        r=canonical[index]
        waveform,sr=namespace['load_audio_waveform'](Path(r['source_video']))
        waveform,sr=namespace['resample_waveform'](waveform,sr,16000)
        fbank=namespace['build_fbank'](waveform,sr,128,10)
        cropped=namespace['crop_fbank_around_time'](fbank,float(r['center_time_seconds']),512,10).numpy().T.copy()
        legacy=np.load(r['original_fbank'],allow_pickle=False)
        assert legacy.shape==(128,512) and np.isfinite(legacy).all()
        with wave.open(str(WORK/'audio'/('%06d.wav'%index)),'rb') as f:
            assert f.getframerate()==16000 and f.getnchannels()==1
            raw=f.readframes(f.getnframes())
        pcm=np.frombuffer(raw,dtype='<i2').astype(np.float32)/32768.
        canonical_wave=torch.from_numpy(pcm).unsqueeze(0)
        canonical_bank=namespace['build_fbank'](canonical_wave,16000,128,10)
        canonical_bank=namespace['crop_fbank_around_time'](canonical_bank,2.56,512,10).numpy().T.copy()
        def zscore(a):
            a=np.asarray(a,dtype=np.float32)
            std=float(a.std())
            return (a-float(a.mean()))/(std if std>=1e-6 else 1.)
        left=zscore(legacy).reshape(-1);right=zscore(canonical_bank).reshape(-1)
        record=dict(category=category,sample_index=index,identity_id=r['identity_id'],
            source_video=r['source_video'],cached_fbank_sha256=sha(r['original_fbank']),
            original_shape=list(legacy.shape),reproduced_max_abs_error=float(np.max(np.abs(legacy-cropped))),
            reproduced_mean_abs_error=float(np.mean(np.abs(legacy-cropped))),
            reproduced_allclose_atol_1e_5=bool(np.allclose(legacy,cropped,rtol=0,atol=1e-5)),
            canonical_vs_legacy_raw_mean_abs_difference=float(np.mean(np.abs(legacy-canonical_bank))),
            canonical_vs_legacy_zscore_cosine=float(np.dot(left,right)/(np.linalg.norm(left)*np.linalg.norm(right))),
            canonical_vs_legacy_zscore_rmse=float(np.sqrt(np.mean((left-right)**2))))
        records.append(record)
        print('FBANK_AUDIT',index,category,'repro_max',record['reproduced_max_abs_error'],
            'canonical_z_cos',record['canonical_vs_legacy_zscore_cosine'],flush=True)
    result=dict(torch=torch.__version__,torchaudio=torchaudio.__version__,
        original_functions_source=str(SOURCE),source_sha256=sha(SOURCE),selection_seed=20261218,
        category_population={k:len(v) for k,v in categories.items()},samples=len(records),records=records,
        reproduced_allclose_count=sum(r['reproduced_allclose_atol_1e_5'] for r in records),
        reproduced_max_abs_error=max(r['reproduced_max_abs_error'] for r in records),
        scope='%d preselected stratified recordings (up to 8 per nonempty category); numerical provenance audit, not an accuracy experiment. No portrait generation.' % len(records))
    (HERE/'native_fbank_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main()
