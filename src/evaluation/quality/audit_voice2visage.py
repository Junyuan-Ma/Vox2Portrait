"""Audit the already-generated supplementary V2V input schedule, without inference."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics
import wave

HERE=Path(__file__).resolve().parent
WORK=Path('/home/mjy/work_log/baseline_evaluation_20261207')
V2V=Path('/home/mjy/CMPC-main/experiments/cmpc/v2v_test/prepared_manifest.csv')
FRONTEND=Path('/home/mjy/Voice2Visage-Deciphering-Faces-from-Voices-main/Voice2Visage/audioIDEmoMask2image_onefile.py')


def main():
    with V2V.open() as f:prepared=list(csv.DictReader(f))
    with (WORK/'test_manifest.csv').open() as f:canonical=list(csv.DictReader(f))
    with (HERE/'audio_window_audit.csv').open() as f:legacy=list(csv.DictReader(f))
    assert len(prepared)==len(canonical)==10413
    rows=[]
    for r,c,l in zip(prepared,canonical,legacy):
        assert r['source_video']==c['source_video'] and r['frame_path']==c['reference_path']
        with wave.open(r['audio_wav'],'rb') as wav:
            assert wav.getframerate()==16000 and wav.getnchannels()==1 and wav.getsampwidth()==2
            ns=wav.getnframes()
        assert ns==int(l['decoded_samples'])
        nf=max(0,1+(ns-400)//160)
        if nf<=512:
            left=0;right=nf
        else:
            center=(int(r['frame_index'])//25)*98
            left=center-256;right=center+256
            if left<0:
                right-=left;left=0
            if right>=nf:
                excess=right-nf+1;left-=excess;right=nf-1
        assert left>=0 and right-left<=512
        start=left*160;end=(right-1)*160+400 if right>left else 0
        a=int(l['canonical_start_sample']);b=int(l['canonical_end_sample'])
        union=max(end,b)-min(start,a)
        rows.append(dict(sample_index=int(c['sample_index']),identity_id=c['identity_id'],
            frame_index=int(r['frame_index']),recorded_fps=float(c['fps']),
            v2v_start_sample=start,v2v_end_sample=end,
            canonical_start_sample=a,canonical_end_sample=b,
            start_delta_ms=(start-a)/16,end_delta_ms=(end-b)/16,
            support_iou=max(0,min(end,b)-max(start,a))/union if union else 1))
    def dist(key):
        values=sorted(r[key] for r in rows)
        return dict(min=values[0],median=statistics.median(values),max=values[-1],mean=statistics.mean(values))
    with (HERE/'voice2visage_window_audit.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result=dict(samples=len(rows),prepared_manifest=str(V2V),frontend=str(FRONTEND),
        frontend_sha256=hashlib.sha256(FRONTEND.read_bytes()).hexdigest(),
        full_wav_frame_counts_match_canonical_decoded_lengths=True,
        assumed_timing='int(frame_index)//25 then 98 fbank frames per second; actual source fps not used by this frontend',
        source_fps_distribution=dict(Counter(str(c['fps']) for c in canonical)),
        start_delta_ms=dist('start_delta_ms'),end_delta_ms=dist('end_delta_ms'),support_iou=dist('support_iou'),
        absolute_start_delta_over_100ms=sum(abs(r['start_delta_ms'])>100 for r in rows),
        absolute_start_delta_over_500ms=sum(abs(r['start_delta_ms'])>500 for r in rows),
        emotion='Additional frame-level emotion2vec features from full source recording, reduced over a native 50-frame time slice. Not the same canonical PCM contract.',
        sampling='Existing V2V outputs use 50 DDIM steps eta=1; local diffusion outputs use 100 DDIM steps eta=0.',
        verdict='Supplementary native-protocol transfer reference; not an equal-audible-window or equal-sampling-budget baseline. No regeneration performed.')
    (HERE/'voice2visage_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('V2V_WINDOW_AUDIT',result['absolute_start_delta_over_100ms'],result['support_iou'],flush=True)


if __name__=='__main__':
    main()
