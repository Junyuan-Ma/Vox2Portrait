"""Audit existing manifests and implied audible windows; never generate images."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
OLD = Path('/home/mjy/CMPC-main')
WORK = Path('/home/mjy/work_log/baseline_evaluation_20261207')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def dump(name, value):
    (HERE / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def absolute(path):
    p = Path(path)
    return str(p if p.is_absolute() else OLD / p)


def main():
    canonical = read_csv(WORK / 'test_manifest.csv')
    assert len(canonical) == 10413
    sources = {
        'diffusion_base5': OLD / 'experiments/cmpc/diffusion/gen_results/train_1120_diffusion_fixed_condition_lpips0.01_5epoch/generated_manifest.csv',
        'current_arcface_52337': OLD / 'experiments/cmpc/diffusion/gen_test_results/arcface_final_52337_test_20261205/generated_manifest.csv',
        'cmu_voice2face': WORK / 'runs/full/cmu_voice2face/generated_manifest.csv',
        'face_from_voice_ast': WORK / 'runs/full/face_from_voice_ast/generated_manifest.csv',
        'voice2visage_random_mask': Path('/home/mjy/work_log/voice2visage_random_mask_20261207/full/random/generated_manifest.csv'),
    }
    inventories = {'real_gt': []}
    for r in canonical:
        inventories['real_gt'].append(dict(sample_index=int(r['sample_index']), identity_id=r['identity_id'],
            source_video=r['source_video'], path=r['reference_path']))
    checks = {}
    parsed = {}
    for method, path in sources.items():
        rows = read_csv(path)
        assert len(rows) == len(canonical), method
        assert len({r['sample_index'] for r in rows}) == len(rows)
        for r, c in zip(rows, canonical):
            assert all(r[k] == c[k] for k in ['sample_index', 'identity_id', 'source_video', 'reference_path']), (method, r['sample_index'])
            assert Path(absolute(r['generated_path'])).is_file(), (method, r['sample_index'])
            if 'generation_status' in r:
                assert r['generation_status'] == 'ok'
        inventories[method] = [dict(sample_index=int(r['sample_index']), identity_id=r['identity_id'],
            source_video=r['source_video'], path=absolute(r['generated_path']),
            expected_sha256=r.get('output_sha256')) for r in rows]
        checks[method] = dict(manifest=str(path), sha256=sha(path), rows=len(rows),
            same_sample_identity_source_gt_order=True, existing_files=len(rows))
        parsed[method] = rows
    pcm_rows = []
    window_rows = []
    for c, cmu, ast in zip(canonical, parsed['cmu_voice2face'], parsed['face_from_voice_ast']):
        index = int(c['sample_index'])
        assert cmu['pcm_sha256'] == ast['pcm_sha256']
        meta_path = WORK / 'audio' / ('%06d.json' % index)
        info = json.loads(meta_path.read_text())
        assert info['source_video'] == c['source_video'] and info['pcm_sha256'] == cmu['pcm_sha256']
        pcm_rows.append(dict(sample_index=index, sha256=info['pcm_sha256']))
        n = info['decoded_samples']
        # Original Kaldi defaults: 25ms window, 10ms hop, snip_edges=True.
        nframes = max(0, 1 + (n - 400) // 160)
        center = int(round(float(c['center_time_seconds']) * 100))
        left = center - 256
        right = left + 512
        if left < 0:
            right -= left
            left = 0
        if right > nframes:
            left -= right - nframes
            right = nframes
            left = max(0, left)
        valid = max(0, right - left)
        old_start = left * 160
        old_end = ((right - 1) * 160 + 400) if valid else 0
        start = info['start_sample']
        end = start + info['audible_samples']
        intersection = max(0, min(old_end, end) - max(old_start, start))
        union = max(old_end, end) - min(old_start, start)
        window_rows.append(dict(sample_index=index, identity_id=c['identity_id'], decoded_samples=n,
            legacy_total_fbank_frames=nframes, legacy_valid_frames=valid, legacy_zero_feature_frames=512-valid,
            legacy_support_start_sample=old_start, legacy_support_end_sample=old_end,
            canonical_start_sample=start, canonical_end_sample=end,
            canonical_right_zero_waveform_samples=info['right_padding_samples'],
            start_delta_ms=(old_start-start)/16, end_delta_ms=(old_end-end)/16,
            support_iou=intersection/union if union else 1,
            boundary_identical=old_start == start and old_end == end))
    counts = Counter(r['identity_id'] for r in canonical)
    short = [r for r in window_rows if r['legacy_valid_frames'] < 512]
    def distribution(key):
        v = sorted(r[key] for r in window_rows)
        return dict(min=v[0], median=statistics.median(v), max=v[-1],
            mean=statistics.mean(v), p95=v[int(.95*(len(v)-1))])
    with (HERE / 'audio_window_audit.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(window_rows[0])); w.writeheader(); w.writerows(window_rows)
    overlap_path = WORK / 'facepp_comparison_20261207/training_data_overlap_audit.json'
    overlap = json.loads(overlap_path.read_text())
    pool_path = Path('/home/mjy/work_log/voice2visage_random_mask_20261207/mask_pool/manifest.json')
    pool = json.loads(pool_path.read_text())
    test_ids = set(counts)
    donors = {r['donor_identity'] for r in pool['rows']}
    assert not donors & test_ids
    assert all(r['mask_donor'] in donors for r in parsed['voice2visage_random_mask'])
    dump('inventory.json', inventories)
    dump('manifest_audit.json', dict(samples=len(canonical), identities=len(counts),
        minimum_samples_per_identity=min(counts.values()), maximum_samples_per_identity=max(counts.values()),
        source_test_manifest=str(WORK/'test_manifest.csv'), test_manifest_sha256=sha(WORK/'test_manifest.csv'),
        methods=checks, cmu_ast_original_pcm_hashes_match_all_rows=True,
        voice2visage_mask_donors=dict(count=len(donors), source_manifest=str(pool_path),
            sha256=sha(pool_path), test_identity_overlap=sorted(donors & test_ids),
            all_used_mask_donors_in_train_pool=True)))
    dump('audio_window_summary.json', dict(samples=len(canonical),
        derivation='Code-and-cached-decoded-length implied support; not proof that current source code exactly produced all legacy files.',
        legacy_frontend='full recording decode/resample, whole-recording mean subtraction, Kaldi 25ms/10ms fbank, then 512-frame crop and zero-feature padding',
        baseline_frontend='canonical 81920-sample waveform crop/pad before native model frontend; CMU VAD/repeat; AST RMS normalization/repeat',
        same_pcm_for_cmu_ast=10413, waveform_pcm_files_content_validation='performed separately by audit_assets.py',
        support_identical_count=sum(r['boundary_identical'] for r in window_rows),
        short_fbank_count=len(short), canonical_waveform_padded_count=sum(r['canonical_right_zero_waveform_samples']>0 for r in window_rows),
        full_512_frames_footprint_ms=(511*160+400)/16,
        canonical_waveform_ms=5120, start_delta_ms=distribution('start_delta_ms'),
        end_delta_ms=distribution('end_delta_ms'), support_iou=distribution('support_iou'),
        exact_fbank_reproduction='pending small deterministic audit; no portrait generation'))
    dump('training_exposure_audit.json', dict(source=str(overlap_path), source_sha256=sha(overlap_path),
        cmu_potential_overlap=overlap['cmu_voice2face']['potential_overlap_full118'],
        cmu_exact_training_membership='unknown; name/config evidence only',
        ast_exact_training_membership='unknown; not resolved by checkpoint tensor shapes',
        local_cmpc_dev_test_overlap=0, local_dev_test_overlap_source='independently counted in experiment_audit/cmpc_unet_20261218/audit_verification.json',
        local_pretrained_vae_face_encoder_training_membership='not established; separate from local paired dev/test split',
        recommendation='Retain public-checkpoint transfer-reference labels. Removing potential CMU overlap is sensitivity only and cannot prove a clean unseen-ID subset.'))
    dump('protocol.json', dict(population=dict(samples=10413, identities=118, split='repeatedly consulted report set'),
        inventory_sha256=sha(HERE/'inventory.json'), extraction_package='torch-fidelity', extraction_version='0.3.0',
        frozen_weights='/home/mjy/.cache/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth',
        frozen_weights_sha256=sha('/home/mjy/.cache/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth'),
        feature_layer='2048', preprocessing='RGB uint8 Pillow Lanczos 256x256, then official extractor TF-compatible bilinear 299x299 and (x-128)/128',
        image_scope='complete existing image; no face detection filtering, alignment or enhancement',
        fid='full-report images, sample covariance ddof=1; no reference population substitution',
        kid=dict(subsets=100, subset_size=1000, degree=3, gamma=1/2048, coef0=1, seed=20261218,
            std_scope='subset Monte Carlo variation, not identity-level or training-seed confidence interval'),
        identity_balanced_sensitivity=dict(clips_per_identity=min(8,min(counts.values())), selection_seed=20261218,
            kid_subset_size=500, kid_subsets=100, fid_reported=False),
        precision='FP32 extraction; TF32 and AMP disabled; official FID/KID formulas',
        authorized_scope='Only existing-image metrics and protocol audit; never train or generate portraits'))
    print(json.dumps(dict(inventories=list(inventories), rows=10413, identities=len(counts),
        short_fbank=len(short), support_identical=sum(r['boundary_identical'] for r in window_rows)), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
