"""FID/KID from cached evaluation features; no image generation or inference."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.append('/home/mjy/miniconda3/envs/voice2visage_new/lib/python3.8/site-packages')
from torch_fidelity.metric_fid import fid_features_to_statistics, fid_statistics_to_metric
from torch_fidelity.metric_kid import kid_features_to_metric, polynomial_mmd


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def dump(name,value):
    path=HERE/name
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(path)


def kid(a,b,settings):
    return kid_features_to_metric(torch.from_numpy(np.asarray(a)),torch.from_numpy(np.asarray(b)),
        kid_subsets=settings['subsets'],kid_subset_size=settings['subset_size'],
        kid_degree=3,kid_gamma=1/2048,kid_coef0=1,rng_seed=settings['seed'],verbose=False)


def main():
    assert (HERE/'extraction_complete.json').exists(), 'Feature extraction must finish first'
    protocol=json.loads((HERE/'protocol.json').read_text())
    inventory=json.loads((HERE/'inventory.json').read_text())
    features={}
    inventory_stats={}
    for method,rows in inventory.items():
        p=HERE/'features'/(method+'.npy')
        d=json.loads((HERE/'features'/(method+'.done.json')).read_text())
        assert sha(p)==d['feature_sha256'] and d['protocol_sha256']==sha(HERE/'protocol.json')
        f=np.load(p,allow_pickle=False)
        assert f.shape==(10413,2048) and np.isfinite(f).all()
        features[method]=f
        metadata=[json.loads(line) for line in (HERE/'features'/(method+'.images.jsonl')).read_text().splitlines()]
        assert len(metadata)==10413
        inventory_stats[method]=dict(images=len(metadata),
            native_sizes=dict(Counter('%dx%d'%tuple(r['native_size']) for r in metadata)),
            unique_original_file_hashes=len({r['file_sha256'] for r in metadata}),
            unique_scored_rgb256_hashes=len({r['scored_rgb256_sha256'] for r in metadata}),
            unreadable_images=0,feature_sha256=d['feature_sha256'])
    real=features['real_gt']
    real_stats=fid_features_to_statistics(torch.from_numpy(real))
    # Analytic translation check validates scale/meaning of the library FID.
    rng=np.random.RandomState(20261218)
    small=rng.normal(size=(128,16)).astype(np.float64)
    delta=np.linspace(-.1,.1,16)
    f1=fid_features_to_statistics(torch.from_numpy(small))
    f2=fid_features_to_statistics(torch.from_numpy(small+delta))
    observed=fid_statistics_to_metric(f1,f2,False)['frechet_inception_distance']
    expected=float(delta@delta)
    assert abs(observed-expected)<1e-8
    # Independent direct kernel sum, on real cached features, checks KID convention.
    a=real[:32].astype(np.float64);b=features['diffusion_base5'][:32].astype(np.float64)
    kaa=(a@a.T/2048+1)**3;kbb=(b@b.T/2048+1)**3;kab=(a@b.T/2048+1)**3
    manual=((kaa.sum()-np.trace(kaa))+(kbb.sum()-np.trace(kbb)))/(32*31)-2*kab.mean()
    official=polynomial_mmd(a,b,degree=3,gamma=1/2048,coef0=1)
    assert abs(float(manual)-float(official))<1e-10
    dump('numerical_verification.json',dict(fid_translation_expected=expected,
        fid_translation_observed=observed,fid_translation_absolute_error=abs(observed-expected),
        kid_direct_kernel_sum=float(manual),kid_official=float(official),
        kid_absolute_error=abs(float(manual)-float(official)),
        extraction_repeats={k:json.loads((HERE/'features'/(k+'.repeat_check.json')).read_text()) for k in inventory}))
    by_id=defaultdict(list)
    for i,r in enumerate(inventory['real_gt']):
        by_id[r['identity_id']].append(i)
    count=protocol['identity_balanced_sensitivity']['clips_per_identity']
    balanced_rng=np.random.RandomState(20261218)
    balanced=np.asarray(sorted(i for identity,indices in sorted(by_id.items())
        for i in balanced_rng.choice(indices,size=count,replace=False)))
    dump('identity_balanced_selection.json',dict(seed=20261218,clips_per_identity=count,
        identities=len(by_id),samples=len(balanced),sample_indices=balanced.tolist(),
        purpose='Equal speaker weights sensitivity; smaller sample size; no FID claim'))
    results={}
    started=time.monotonic()
    for method,f in features.items():
        if method=='real_gt':continue
        stat=fid_features_to_statistics(torch.from_numpy(f))
        value=fid_statistics_to_metric(stat,real_stats,False)['frechet_inception_distance']
        k=kid(f,real,protocol['kid'])
        balanced_settings=dict(subsets=100,subset_size=500,seed=20261218)
        bk=kid(f[balanced],real[balanced],balanced_settings)
        results[method]=dict(samples=len(f),identities=118,fid=value,
            kid_mean=k['kernel_inception_distance_mean'],kid_subset_std=k['kernel_inception_distance_std'],
            kid_x1000_mean=1000*k['kernel_inception_distance_mean'],
            kid_x1000_subset_std=1000*k['kernel_inception_distance_std'],
            identity_balanced=dict(samples=len(balanced),clips_per_identity=count,
                kid_mean=bk['kernel_inception_distance_mean'],kid_subset_std=bk['kernel_inception_distance_std']))
        print('METRICS',method,json.dumps(results[method]),'elapsed_s',round(time.monotonic()-started,1),flush=True)
        dump('metrics_partial.json',results)
    # Post-audit rule fixed without consulting scores: remove every test row whose
    # original YouTube source occurs in local paired training. This uses existing
    # features only and is not a new unseen-ID benchmark or a regenerated output.
    split=json.loads((HERE/'source_split_audit.json').read_text())
    shared=set(split['shared_youtube_ids'])
    source_keep=np.asarray([i for i,r in enumerate(inventory['real_gt']) if Path(r['source_video']).parent.name not in shared])
    source_sensitivity={}
    source_real=real[source_keep]
    source_stat=fid_features_to_statistics(torch.from_numpy(source_real))
    for method in ['diffusion_base5','current_arcface_52337']:
        f=features[method][source_keep]
        fv=fid_statistics_to_metric(fid_features_to_statistics(torch.from_numpy(f)),source_stat,False)['frechet_inception_distance']
        kv=kid(f,source_real,protocol['kid'])
        source_sensitivity[method]=dict(samples=len(f),
            identities=len({inventory['real_gt'][i]['identity_id'] for i in source_keep}),
            fid=fv,kid_mean=kv['kernel_inception_distance_mean'],kid_subset_std=kv['kernel_inception_distance_std'])
        print('SOURCE_FILTER_SENSITIVITY',method,json.dumps(source_sensitivity[method]),flush=True)
    dump('source_filtered_sensitivity.json',dict(rule='Exclude all test rows sharing a YouTube source ID with local dev, independent of scores',
        excluded_samples=len(real)-len(source_keep),retained_samples=len(source_keep),
        metrics=source_sensitivity,
        limitation='Source-disjoint relative to local paired dev only. Pretrained model exposure remains unknown. Selection defined after audit; supplementary sensitivity, not a new blind test.'))
    dump('metrics.json',dict(protocol_sha256=sha(HERE/'protocol.json'),
        metrics=results,inventory_statistics=inventory_stats,
        wall_seconds=time.monotonic()-started,
        interpretation='All rows compare archived images to local test GT; KID subset std is not a population CI; public-checkpoint training coverage and audible-input contracts differ.',
        fid_implementation='torch-fidelity 0.3.0, TF-compatible Inception 2048; do not label as Clean-FID',
        kid_scale='raw values and x1000 both reported',
        no_portrait_generator_loaded=True,no_training=True))
    with (HERE/'metrics.csv').open('w',newline='') as f:
        columns=['method','samples','identities','fid','kid_mean','kid_subset_std','kid_x1000_mean','kid_x1000_subset_std',
            'balanced_samples','balanced_kid_mean','balanced_kid_subset_std']
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
        for method,r in results.items():
            w.writerow(dict(method=method,**{k:v for k,v in r.items() if k!='identity_balanced'},
                balanced_samples=r['identity_balanced']['samples'],
                balanced_kid_mean=r['identity_balanced']['kid_mean'],
                balanced_kid_subset_std=r['identity_balanced']['kid_subset_std']))
    print('METRICS_COMPLETE',flush=True)


if __name__=='__main__':
    main()
