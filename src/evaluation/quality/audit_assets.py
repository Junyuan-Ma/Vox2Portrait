"""Read-only validation of existing PCM and published evaluation assets."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import wave

HERE=Path(__file__).resolve().parent
WORK=Path('/home/mjy/work_log/baseline_evaluation_20261207')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def check_pcm(index):
    path=WORK/'audio'/('%06d.wav'%index)
    meta=json.loads(path.with_suffix('.json').read_text())
    with wave.open(str(path),'rb') as f:
        assert (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes())==(1,2,16000,81920)
        raw=f.readframes(f.getnframes())
    assert hashlib.sha256(raw).hexdigest()==meta['pcm_sha256'],index
    return True


def main():
    with ThreadPoolExecutor(max_workers=4) as pool:
        pcm_ok=sum(pool.map(check_pcm,range(10413)))
    weights={}
    protocols={}
    for method in ['cmu_voice2face','face_from_voice_ast']:
        p=WORK/'runs/full'/method/'generation_protocol.json'
        g=json.loads(p.read_text())
        protocols[method]=dict(path=str(p),sha256=sha(p),frontend=g['frontend'],
            resolution=g['native_resolution'],source_commit=g['source_commit'],seed=g['seed'])
        for path,digest in g['weights_sha256'].items():
            actual=sha(path);assert actual==digest,path
            weights[path]=actual
    snapshots={}
    for label,dirname in [('base5','base5_scoring'),('final','current_scoring')]:
        p=WORK/'current_comparison_20261207'/dirname/'image_records.json'
        records=json.loads(p.read_text())
        snapshots[label]=dict(source=str(p),sha256=sha(p),
            statuses=dict(Counter(r.get('status') for r in records)),
            face_counts=dict(Counter(r.get('face_count') for r in records)))
    evidence_paths=[
        Path('/home/mjy/CMPC-main/experiments/cmpc/prepare_voxceleb2_mp4_transformer.py'),
        Path('/home/mjy/CMPC-main/experiments/cmpc/diffusion/generate_test_faces.py'),
        Path('/home/mjy/CMPC-main/experiments/cmpc/diffusion/dataset.py'),
        WORK/'generate_available.py',WORK/'prepare_protocol.py',WORK/'protocol.json',
        WORK/'sources/cmu_voice2face/config.py',WORK/'sources/face_from_voice_ast/README.md',
        WORK/'sources/face_from_voice_ast/src/train/train_ast.py',
        Path('/home/mjy/work_log/voice2visage_random_mask_20261207/generate.py'),
        Path('/home/mjy/work_log/voice2visage_random_mask_20261207/build_mask_pool.py'),
    ]
    result=dict(canonical_pcm=dict(files_checked=10413,valid=pcm_ok,
        original_bytes_match_saved_pcm_sha256=True),weights_sha256=weights,
        run_protocols=protocols,cached_detection_records=snapshots,
        sources={str(p):sha(p) for p in evidence_paths},
        gt_access_audit=dict(script=str(evidence_paths[1]),
            observation='Archived generator loads GT images and encodes the first GT once to obtain a shape tuple; encoded values are discarded. Context uses audio and training bank. This violates a literal no-GT-file-access contract but source code does not pass GT appearance values to the sampler.',
            consequence='Do not claim zero test-image access for archived runs. A future pure-audio entrypoint should use the fixed (3,64,64) shape. No generator is changed or rerun in this audit.',
            limitation='Current source inspection is not a historical execution trace; full-run summaries do not preserve sampling seed or source hash.'),
        web_sources=[
            'https://github.com/toshas/torch-fidelity',
            'https://github.com/Kacper-Pietkun/Speech-to-face#used-datasets',
            'https://github.com/cmu-mlsp/reconstructing_faces_from_voices/blob/master/config.py'])
    (HERE/'asset_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('ASSET_AUDIT_COMPLETE PCM',pcm_ok,'published weights',len(weights),flush=True)


if __name__=='__main__':
    main()
