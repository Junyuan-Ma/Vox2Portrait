"""Paired diagnostic analysis; identity-cluster intervals and explicit coverage."""
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parent
MODELS=['base5','finetune_final']
PROTOCOLS=['fixed_r50','aligned_r50','aligned_webface42m']

def write(name,data):
    (ROOT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def mean(x):
    x=np.asarray(x,dtype=float);x=x[np.isfinite(x)]
    return float(x.mean()) if len(x) else None

def norm(x):
    return x/np.linalg.norm(x)

def paired(a,b,ids):
    a=np.asarray(a,float);b=np.asarray(b,float);ids=np.asarray(ids)
    ok=np.isfinite(a)&np.isfinite(b)
    chosen=sorted(set(ids[ok]));d=np.array([(b-a)[ok&(ids==i)].mean() for i in chosen])
    if not len(d):return dict(n_queries=0,n_identities=0)
    rng=np.random.default_rng(20261205)
    boot=d[rng.integers(0,len(d),(10000,len(d)))].mean(1)
    return dict(n_queries=int(ok.sum()),n_identities=len(chosen),before=mean(a[ok]),after=mean(b[ok]),
                delta_query_mean=mean((b-a)[ok]),delta_id_macro_mean=mean(d),
                delta_id_bootstrap_95ci=np.quantile(boot,[.025,.975]).tolist(),
                interval_scope='Paired identity clusters, fixed selected clips/noises/gallery; not full-population uncertainty')

def main():
    cases=json.loads((ROOT/'cases.json').read_text());N=len(cases)
    records={m:[json.loads(s) for s in (ROOT/m/'records.jsonl').read_text().splitlines()] for m in MODELS}
    gens={m:json.loads((ROOT/m/'generation.json').read_text()) for m in MODELS}
    assert all(len(records[m])==N and gens[m]['finished'] for m in MODELS)
    for i,c in enumerate(cases):
        for m in MODELS:
            assert all(records[m][i][k]==v for k,v in c.items())
        assert records['base5'][i]['initial_noise_sha256']==records['finetune_final'][i]['initial_noise_sha256']
    for key in ['bank_sha256','sample_selection_sha256','config_source_sha256','ddim_steps','eta','sampler_source_sha256']:
        assert gens['base5'][key]==gens['finetune_final'][key]
    states={m:json.loads((ROOT/m/'checkpoint_metadata.json').read_text())['state_sha256'] for m in MODELS}
    frozen={k:states['base5'][k]==states['finetune_final'][k] for k in states['base5']}
    assert frozen['cmpc_model'] and frozen['vae'] and not frozen['unet'] and not frozen['projector']
    conditions={m:np.load(ROOT/m/'conditions.npz') for m in MODELS}
    assert np.array_equal(conditions['base5']['raw_voice'],conditions['finetune_final']['raw_voice'])
    verification=dict(checkpoints=gens,parameter_groups_equal=frozen,raw_voice_embeddings_equal=True,
        condition_shape=list(conditions['base5']['conditions'].shape),noise_sha256_paired_equal=True,
        sampler={m:json.loads((ROOT/m/'sampler_verification.json').read_text()) for m in MODELS})
    features=np.load(ROOT/'features.npz');loc={p:i for i,p in enumerate(features['paths'].tolist())}
    per_query=[];result={};control={};positive={};coverage={};condition_stats={}

    for suite in ['controlled8','heldout118']:
        ix=[i for i,c in enumerate(cases) if c['suite']==suite]
        cs=[cases[i] for i in ix];ids=np.array([c['identity_id'] for c in cs]);identities=sorted(set(ids))
        genders={c['identity_id']:c['gender'] for c in cs}
        refs={j:sorted(set(c['reference_path'] for c in cs if c['identity_id']==j)) for j in identities}
        assert all(len(v)==2 and Path(v[0]).parent.name!=Path(v[1]).parent.name for v in refs.values())
        result[suite]={};control[suite]={};positive[suite]={};coverage[suite]={};condition_stats[suite]={}
        for protocol in PROTOCOLS:
            archive=features[protocol]
            def get(path):return archive[loc[path]]
            def vector_valid(x):return bool(np.isfinite(x).all())
            def queries(paths):
                out={k:[] for k in ['paired_gt_cos','crossvideo_gt_cos','samegender_wrong_gt_cos','samegender_margin','retrieval_r1','retrieval_r5','samegender_retrieval_r1']}
                for c,path in zip(cs,paths):
                    f=get(path);own=c['identity_id'];rp=c['reference_path'];other=[p for p in refs[own] if Path(p).parent.name!=Path(rp).parent.name]
                    pairedgt=get(rp);cross=get(other[0]);gallery=[]
                    for j in identities:
                        vectors=[get(p) for p in (other if j==own else refs[j])]
                        if not all(vector_valid(v) for v in vectors):gallery.append(np.full(512,np.nan))
                        else:gallery.append(norm(np.mean(vectors,axis=0)))
                    gallery=np.stack(gallery);valid=vector_valid(f) and np.isfinite(gallery).all()
                    if valid:
                        sims=gallery@f;k=identities.index(own);wrong=[j for j,name in enumerate(identities) if name!=own and genders[name]==c['gender']]
                        same=[j for j,name in enumerate(identities) if genders[name]==c['gender']]
                        rank=int(np.count_nonzero(sims>sims[k]))+1
                        vals=[float(f@pairedgt) if vector_valid(pairedgt) else np.nan,float(f@cross),float(sims[wrong].mean()),
                              float(sims[k]-sims[wrong].mean()),float(rank==1),float(rank<=5),float(sims[same].argmax()==same.index(k))]
                    else:vals=[np.nan]*len(out)
                    for key,value in zip(out,vals):out[key].append(value)
                return out
            positive[suite][protocol]={k:mean(v) for k,v in queries([c['reference_path'] for c in cs]).items()}
            arrays={m:queries([records[m][i]['generated_path'] for i in ix]) for m in MODELS}
            result[suite][protocol]={k:paired(arrays['base5'][k],arrays['finetune_final'][k],ids) for k in arrays['base5']}
            coverage[suite][protocol]={'reference_valid':sum(vector_valid(get(p)) for ps in refs.values() for p in ps),'reference_total':2*len(identities)}
            for m in MODELS:
                coverage[suite][protocol][m]=dict(valid=sum(vector_valid(get(records[m][i]['generated_path'])) for i in ix),total=len(ix))
                for q,i in enumerate(ix):
                    per_query.append(dict(suite=suite,protocol=protocol,model=m,case_index=i,identity_id=ids[q],**{k:(float(v[q]) if np.isfinite(v[q]) else '') for k,v in arrays[m].items()}))
            pairs={k:[] for k in ['same_noise_same_id_different_voice','same_noise_different_id_same_gender','different_noise_same_audio','different_noise_different_id']}
            for x in range(len(cs)):
                for y in range(x+1,len(cs)):
                    a,b=cs[x],cs[y];same_id=a['identity_id']==b['identity_id'];same_noise=a['seed']==b['seed'];same_voice=a['audio_path']==b['audio_path']
                    if same_noise and same_id and not same_voice:pairs['same_noise_same_id_different_voice'].append((x,y))
                    if same_noise and not same_id and a['gender']==b['gender']:pairs['same_noise_different_id_same_gender'].append((x,y))
                    if not same_noise and same_voice:pairs['different_noise_same_audio'].append((x,y))
                    if not same_noise and not same_id:pairs['different_noise_different_id'].append((x,y))
            control[suite][protocol]={}
            for kind,ps in pairs.items():
                values={}
                for m in MODELS:
                    vectors=[get(records[m][i]['generated_path']) for i in ix]
                    values[m]=np.array([vectors[a]@vectors[b] for a,b in ps])
                common=np.isfinite(values['base5'])&np.isfinite(values['finetune_final'])
                control[suite][protocol][kind]=dict(total_pairs=len(ps),common_valid_pairs=int(common.sum()),
                    before=mean(values['base5'][common]),after=mean(values['finetune_final'][common]),
                    delta=mean((values['finetune_final']-values['base5'])[common]),
                    caveat='Pairs share identities/images; pair counts are not independent sample sizes')
        for name in ['lpips_to_gt','raw_output_clipped_fraction']:
            result[suite][name]=paired([records['base5'][i][name] for i in ix],[records['finetune_final'][i][name] for i in ix],ids)
        for m in MODELS:
            condition_stats[suite][m]={}
            for kind in ['raw_voice','conditions']:
                v=conditions[m][kind][ix].reshape(len(ix),-1);v=v/np.linalg.norm(v,axis=1,keepdims=True)
                same=[];wrong=[]
                for a in range(len(ix)):
                    for b in range(a+1,len(ix)):
                        if cs[a]['audio_path']==cs[b]['audio_path']:continue
                        sim=float(v[a]@v[b])
                        if ids[a]==ids[b]:same.append(sim)
                        elif cs[a]['gender']==cs[b]['gender']:wrong.append(sim)
                condition_stats[suite][m][kind]=dict(same_id_cross_video=mean(same),different_id_same_gender=mean(wrong),gap=mean(same)-mean(wrong))

    image_stats=json.loads((ROOT/'image_statistics.json').read_text())
    stats_summary={}
    held=[i for i,c in enumerate(cases) if c['suite']=='heldout118']
    for key in ['red_minus_mean_green_blue','laplacian_variance','near_extreme_pixel_fraction']:
        stats_summary[key]=paired([image_stats[records['base5'][i]['generated_path']][key] for i in held],
                                 [image_stats[records['finetune_final'][i]['generated_path']][key] for i in held],
                                 [cases[i]['identity_id'] for i in held])
    metrics=dict(protocol='Paired, common-valid queries; cosine higher better, LPIPS lower better; rank gallery excludes query-source video for correct ID',
                 scope=json.loads((ROOT/'selection_protocol.json').read_text()),coverage=coverage,paired_metrics=result,
                 generated_pair_metrics=control,real_face_positive_control=positive,condition_separation=condition_stats,
                 image_statistics_proxies=stats_summary,verification=verification,
                 baseline_reproduction=json.loads((ROOT/'baseline_reproduction.json').read_text()))
    write('comparison_metrics.json',metrics)
    with (ROOT/'query_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(per_query[0]));w.writeheader();w.writerows(per_query)
    compact=[]
    for suite in result:
        for protocol in PROTOCOLS:
            for metric,data in result[suite][protocol].items():
                compact.append(dict(suite=suite,protocol=protocol,metric=metric,**{k:data.get(k) for k in ['before','after','delta_query_mean','n_queries','n_identities']},ci95_low=data['delta_id_bootstrap_95ci'][0],ci95_high=data['delta_id_bootstrap_95ci'][1]))
    with (ROOT/'summary_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(compact[0]));w.writeheader();w.writerows(compact)
    sheets(cases,records)
    print(json.dumps(dict(heldout=result['heldout118'],controlled=control['controlled8'],coverage=coverage['heldout118'],positive=positive['heldout118']),indent=2))

def sheets(cases,records):
    def sheet(rows,headers,name):
        tile=144;top=32;left=110
        image=Image.new('RGB',(left+tile*len(headers),top+(tile+20)*len(rows)),'white');d=ImageDraw.Draw(image)
        for j,h in enumerate(headers):d.text((left+j*tile+3,7),h,fill='black')
        for i,(label,paths) in enumerate(rows):
            y=top+i*(tile+20);d.text((2,y+60),label,fill='black')
            for j,p in enumerate(paths):
                with Image.open(p) as im:image.paste(im.convert('RGB').resize((tile,tile)),(left+j*tile,y))
        image.save(ROOT/name)
    c=[r for r in cases if r['suite']=='controlled8'];ids=list(dict.fromkeys(r['identity_id'] for r in c));rows=[]
    for id_ in ids:
        own=[r for r in c if r['identity_id']==id_];paths=[r['reference_path'] for r in own[:2]]
        for seed in [1701,2903]:
            for voice in [1,2]:
                i=next(r['case_index'] for r in own if r['seed']==seed and r['voice_index']==voice)
                paths.extend(records[m][i]['generated_path'] for m in MODELS)
        rows.append((id_,paths))
    sheet(rows,['GT v1','GT v2','base s1v1','fine s1v1','base s1v2','fine s1v2','base s2v1','fine s2v1','base s2v2','fine s2v2'],'controlled_comparison.png')
    h=[r for r in cases if r['suite']=='heldout118'];ids=sorted(set(r['identity_id'] for r in h));rows=[]
    for k in np.linspace(0,len(ids)-1,12,dtype=int):
        own=[r for r in h if r['identity_id']==ids[k]];paths=[r['reference_path'] for r in own]
        for r in own:paths.extend(records[m][r['case_index']]['generated_path'] for m in MODELS)
        rows.append((ids[k],paths))
    sheet(rows,['GT v1','GT v2','base v1','fine v1','base v2','fine v2'],'heldout_preselected12.png')

if __name__=='__main__':main()
