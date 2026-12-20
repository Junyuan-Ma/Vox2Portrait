"""Common CPU FP32 face metrics and GPU LPIPS for new, shared-input runs."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

ROOT=Path('/home/mjy/work_log/baseline_evaluation_20261207')
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def atomicj(path,value):
 tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def normalize(x):
 x=np.asarray(x,dtype=np.float32).reshape(-1);norm=np.linalg.norm(x)
 if not np.isfinite(x).all() or norm<1e-8:raise ValueError('nonfinite/zero face embedding')
 return x/norm

def init_worker(protocol,cache):
 global DETECTOR,RECOGNIZERS,CACHE,CACHE_TAG
 import onnxruntime as ort
 from insightface.model_zoo.scrfd import SCRFD
 from insightface.model_zoo.arcface_onnx import ArcFaceONNX
 import cv2
 cv2.setNumThreads(1)
 opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1;opts.log_severity_level=3
 provider=protocol['metric_runtime']['provider']
 if provider=='CUDAExecutionProvider':ort.preload_dlls(directory='')
 def session(p):
  providers=[('CUDAExecutionProvider',{'device_id':0,'use_tf32':0,'cudnn_conv_algo_search':'HEURISTIC'})] if provider=='CUDAExecutionProvider' else ['CPUExecutionProvider']
  s=ort.InferenceSession(p,sess_options=opts,providers=providers)
  if s.get_providers()[0]!=provider:raise RuntimeError('requested face provider unavailable; no silent CPU fallback')
  return s
 det=protocol['detector'];DETECTOR=SCRFD(det['path'],session(det['path']))
 DETECTOR.prepare(ctx_id=-1,input_size=(256,256),det_thresh=.5);DETECTOR.nms_thresh=.4
 RECOGNIZERS={name:ArcFaceONNX(spec['path'],session(spec['path'])) for name,spec in protocol['recognizers'].items()}
 CACHE=Path(cache)
 CACHE_TAG=hashlib.sha256(json.dumps({'detector':det,'recognizers':protocol['recognizers'],'RGB256':'Pillow Lanczos','runtime':provider+' FP32 TF32off'},sort_keys=True).encode()).hexdigest()[:16]

def extract(path):
 import cv2
 from insightface.utils.face_align import norm_crop2
 detail={'path':path,'status':'pending'}
 features=np.full((2,512),np.nan,dtype=np.float32)
 try:
  digest=sha(path);cache=CACHE/f'{digest}_{CACHE_TAG}.npz'
  if cache.exists():
   with np.load(cache,allow_pickle=False) as z:
    features=z['features'];detail=json.loads(str(z['detail']))
   detail['path']=path
   return path,features,detail
  with Image.open(path) as image:
   image.load();detail['native_size']=list(image.size)
   if image.width!=image.height:raise ValueError('nonsquare input')
   rgb=np.asarray(image.convert('RGB').resize((256,256),Image.Resampling.LANCZOS))
  bgr=rgb[:,:,::-1].copy();boxes,points=DETECTOR.detect(bgr,max_num=0)
  detail.update(image_sha256=digest,face_count=len(boxes))
  if len(boxes)==0:detail['status']='no_face'
  else:
   selected=max(range(len(boxes)),key=lambda i:((boxes[i,2]-boxes[i,0])*(boxes[i,3]-boxes[i,1]),boxes[i,4],-i))
   aligned,matrix=norm_crop2(bgr,points[selected],image_size=112)
   if not np.isfinite(matrix).all():raise ValueError('invalid landmark alignment')
   for i,recognizer in enumerate(RECOGNIZERS.values()):features[i]=normalize(recognizer.get_feat(aligned))
   detail.update(status='ok',selected_box=boxes[selected].tolist(),landmarks=points[selected].tolist())
  temporary=cache.with_name(cache.name+f'.{os.getpid()}.tmp.npz')
  np.savez_compressed(temporary,features=features,detail=np.asarray(json.dumps(detail)))
  temporary.replace(cache)
 except Exception as e:detail.update(status='error',error=str(e))
 return path,features,detail

def extract_many(paths):
 """Same detector/alignment; batch the two recognition forwards for throughput."""
 from insightface.utils.face_align import norm_crop2
 results={};pending=[];crops=[]
 for path in paths:
  detail={'path':path,'status':'pending'};features=np.full((2,512),np.nan,dtype=np.float32)
  try:
   digest=sha(path);cache=CACHE/f'{digest}_{CACHE_TAG}.npz'
   if cache.exists():
    with np.load(cache,allow_pickle=False) as z:features=z['features'];detail=json.loads(str(z['detail']))
    detail['path']=path;results[path]=(path,features,detail);continue
   with Image.open(path) as im:
    im.load();detail['native_size']=list(im.size)
    if im.width!=im.height:raise ValueError('nonsquare input')
    rgb=np.asarray(im.convert('RGB').resize((256,256),Image.Resampling.LANCZOS))
   bgr=rgb[:,:,::-1].copy();boxes,points=DETECTOR.detect(bgr,max_num=0)
   detail.update(image_sha256=digest,face_count=len(boxes))
   if len(boxes):
    selected=max(range(len(boxes)),key=lambda i:((boxes[i,2]-boxes[i,0])*(boxes[i,3]-boxes[i,1]),boxes[i,4],-i))
    aligned,matrix=norm_crop2(bgr,points[selected],image_size=112)
    if not np.isfinite(matrix).all():raise ValueError('invalid landmark alignment')
    detail.update(status='ok',selected_box=boxes[selected].tolist(),landmarks=points[selected].tolist(),recognition_batch_size=len(paths))
    crops.append(aligned);pending.append((path,features,detail,cache))
   else:
    detail['status']='no_face';pending.append((path,features,detail,cache))
  except Exception as e:detail.update(status='error',error=str(e));results[path]=(path,features,detail)
 good=[item for item in pending if item[2]['status']=='ok']
 if good:
  for rec_i,recognizer in enumerate(RECOGNIZERS.values()):
   batch=recognizer.get_feat(crops)
   assert batch.shape==(len(good),512)
   for item,x in zip(good,batch):item[1][rec_i]=normalize(x)
 for path,features,detail,cache in pending:
  temporary=cache.with_name(cache.name+f'.{os.getpid()}.tmp.npz')
  np.savez_compressed(temporary,features=features,detail=np.asarray(json.dumps(detail)));temporary.replace(cache)
  results[path]=(path,features,detail)
 return [results[p] for p in paths]

def summarize(rows,key,mask=None):
 values=[r[key] for r in rows if r.get(key) is not None and (mask is None or int(r['sample_index']) in mask)]
 groups=defaultdict(list)
 for r in rows:
  if r.get(key) is not None and (mask is None or int(r['sample_index']) in mask):groups[r['identity_id']].append(r[key])
 return dict(valid=len(values),pair_mean=float(np.mean(values)) if values else None,
             identity_macro=float(np.mean([np.mean(v) for v in groups.values()])) if groups else None,
             identities=len(groups))

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--runs',nargs='+',required=True,type=Path)
 parser.add_argument('--output',required=True,type=Path);parser.add_argument('--pilot',action='store_true')
 parser.add_argument('--workers',type=int,default=3);parser.add_argument('--lpips-device',default='cuda')
 parser.add_argument('--face-provider',choices=['CPUExecutionProvider','CUDAExecutionProvider'],default='CUDAExecutionProvider')
 parser.add_argument('--with-clip',action='store_true')
 parser.add_argument('--smoke-count',type=int,default=0,help='Explicit small engineering check; never reported as benchmark.')
 args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
 protocol=json.loads((ROOT/'protocol.json').read_text())
 protocol['metric_runtime']['provider']=args.face_provider
 protocol['metric_runtime']['tf32']=False
 for spec in [protocol['detector'],*protocol['recognizers'].values()]:
  if sha(spec['path'])!=spec['sha256']:raise ValueError('metric checkpoint hash differs')
 with (ROOT/'test_manifest.csv').open(newline='') as f:canonical=list(csv.DictReader(f))
 if args.pilot:
  chosen=set(json.loads((ROOT/'pilot_indices.json').read_text()));canonical=[r for r in canonical if int(r['sample_index']) in chosen]
 if args.smoke_count:canonical=canonical[:args.smoke_count]
 lookup={int(r['sample_index']):r for r in canonical};methods={};run_protocols={}
 expected=list(lookup)
 # Supplementary scoring of archived outputs: native audio, not shared PCM.
 assert len(args.runs)==1
 directory=args.runs[0].resolve()
 with (directory/'generated_manifest.csv').open(newline='') as f:rows=list(csv.DictReader(f))
 assert len(rows)==len(canonical) and len({r['sample_index'] for r in rows})==len(rows)
 for r,t in zip(rows,canonical):
  assert all(r[k]==t[k] for k in ['sample_index','identity_id','source_video','reference_path'])
  r['generated_path']=str(Path('/home/mjy/CMPC-main')/r['generated_path'])
  assert Path(r['generated_path']).is_file()
  r['generation_status']='ok'
 methods['diffusion_base5']=rows
 run_protocols['diffusion_base5']={'manifest':str(directory/'generated_manifest.csv'),'manifest_sha256':sha(directory/'generated_manifest.csv'),'generation_summary':json.loads((directory/'summary.json').read_text()),'audio_contract':'archived native fbank; canonical PCM equivalence unverified','GT_used_for_generation':'not re-audited in supplementary scoring'}
 scope='engineering_smoke_'+str(args.smoke_count) if args.smoke_count else ('pilot236' if args.pilot else 'full10413')
 atomicj(out/'protocol.json',dict(evaluation=protocol,runs=run_protocols,scope=scope,
                               scoring_code_sha256=sha(Path(__file__)),common_pcm_hash_check='NOT VERIFIED: archived native audio; same test pairs and scoring only'))
 paths=sorted({r['reference_path'] for r in canonical}|{r['generated_path'] for rows in methods.values() for r in rows if r['generation_status']=='ok'})
 cache=ROOT/'face_feature_cache';cache.mkdir(exist_ok=True)
 feature_map={};details=[];started=time.monotonic()
 from contextlib import nullcontext
 if args.face_provider=='CUDAExecutionProvider':init_worker(protocol,str(cache))
 manager=ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),initializer=init_worker,initargs=(protocol,str(cache))) if args.face_provider=='CPUExecutionProvider' else nullcontext(None)
 with manager as pool:
  items=pool.map(extract,paths,chunksize=8) if pool is not None else (item for start in range(0,len(paths),16) for item in extract_many(paths[start:start+16]))
  for i,(path,features,detail) in enumerate(items,1):
   feature_map[path]=features;details.append(detail)
   if i==1 or i%128==0 or i==len(paths):print('FACE_FEATURES',i,'/',len(paths),'elapsed',round(time.monotonic()-started,1),flush=True)
 atomicj(out/'image_records.json',details)
 np.savez_compressed(out/'face_features.npz',paths=np.asarray(paths),features=np.stack([feature_map[p] for p in paths]))
 # Precompute gallery identity/video feature sums for efficient cross-video exclusions.
 identities=sorted({r['identity_id'] for r in canonical});sex={r['identity_id']:r['metadata_sex'] for r in canonical}
 results={};names=list(protocol['recognizers'])
 for method,rows in methods.items():
  scored=[]
  for rec_i,name in enumerate(names):
   by_id=defaultdict(list);by_video=defaultdict(list)
   for r in canonical:
    f=feature_map[r['reference_path']][rec_i]
    if np.isfinite(f).all():by_id[r['identity_id']].append(f);by_video[(r['identity_id'],r['youtube_video'])].append(f)
   totals={k:np.stack(v).sum(0) for k,v in by_id.items()};counts={k:len(v) for k,v in by_id.items()}
   video_sums={k:np.stack(v).sum(0) for k,v in by_video.items()}
   for r in rows:
    item=dict(sample_index=int(r['sample_index']),identity_id=r['identity_id'],recognizer=name,
              generation_status=r['generation_status'],paired_gt_cosine=None,crossvideo_id_r1=None,
              crossvideo_id_r5=None,samegender_correct_minus_wrong_margin=None)
    if r['generation_status']=='ok':
     f=feature_map[r['generated_path']][rec_i];gt=feature_map[r['reference_path']][rec_i]
     if np.isfinite(f).all():
      if np.isfinite(gt).all():item['paired_gt_cosine']=float(np.clip(np.dot(f,gt),-1,1))
      youtube=lookup[item['sample_index']]['youtube_video'];gallery=[];gallery_ids=[]
      for ident in identities:
       if ident not in totals:continue
       key=(ident,youtube);n=counts[ident]-len(by_video.get(key,[]))
       if n==0:continue
       value=totals[ident]-video_sums.get(key,0)
       if np.linalg.norm(value)<1e-8:continue
       gallery.append(normalize(value));gallery_ids.append(ident)
      if r['identity_id'] in gallery_ids and len(gallery_ids)>1:
       scores=np.stack(gallery)@f;correct=gallery_ids.index(r['identity_id']);order=np.argsort(-scores,kind='stable')
       item['crossvideo_id_r1']=float(order[0]==correct);item['crossvideo_id_r5']=float(correct in order[:5])
       wrong=[scores[j] for j,ident in enumerate(gallery_ids) if ident!=r['identity_id'] and sex[ident]==sex[r['identity_id']]]
       if wrong:item['samegender_correct_minus_wrong_margin']=float(scores[correct]-np.mean(wrong))
    scored.append(item)
  results[method]=scored
  print('IDENTITY_METRICS',method,'done',flush=True)
 # LPIPS loads only the audited local CNN cache; no downloads during scoring.
 sys.path.insert(0,str(ROOT/'deps'))
 import torch,lpips
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 device=torch.device(args.lpips_device)
 import torch.hub
 def offline(*a,**kw):raise RuntimeError('metric attempted a network download')
 torch.hub.download_url_to_file=offline
 alex=Path('/home/mjy/.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth')
 if not alex.exists():raise FileNotFoundError('local AlexNet checkpoint missing')
 model=lpips.LPIPS(net='alex',version='0.1').to(device).eval().requires_grad_(False)
 weights=ROOT/'deps/lpips/weights/v0.1/alex.pth'
 atomicj(out/'lpips_protocol.json',dict(version='0.1',net='alex',alexnet_sha256=sha(alex),lpips_sha256=sha(weights),
                                      normalization='RGB256 Lanczos -> [-1,1]',precision='FP32',device=str(device),torch=torch.__version__))
 def tensor(path):
  with Image.open(path) as im:array=np.asarray(im.convert('RGB').resize((256,256),Image.Resampling.LANCZOS)).copy()
  return torch.from_numpy(array).permute(2,0,1).float()/127.5-1
 lpips_rows={}
 with torch.inference_mode():
  for method,rows in methods.items():
   lpips_rows[method]=[]
   for start in range(0,len(rows),32):
    group=rows[start:start+32];good=[r for r in group if r['generation_status']=='ok']
    vals={}
    if good:
     generated=torch.stack([tensor(r['generated_path']) for r in good]).to(device)
     references=torch.stack([tensor(r['reference_path']) for r in good]).to(device)
     values=model(generated,references).flatten().cpu().tolist()
     vals={int(r['sample_index']):float(v) for r,v in zip(good,values)}
    lpips_rows[method].extend(dict(sample_index=int(r['sample_index']),identity_id=r['identity_id'],lpips=vals.get(int(r['sample_index']))) for r in group)
    if start%512==0:print('LPIPS',method,min(start+32,len(rows)),'/',len(rows),flush=True)
 summary={'scope':scope,'expected_samples':len(canonical),'identities':len(identities),'methods':{},'paired_differences':{},
          'limitations':['Published checkpoint pretraining-ID overlap is not yet fully audited; report-set evaluation is not proof of unseen-ID generalization.',
                        'Archived current-model outputs use native fbank; equal audible PCM with new baselines is not verified. Same test pairs and scoring only.']}
 clip_rows={}
 if args.with_clip:
  from types import SimpleNamespace
  sys.path.insert(0,'/home/mjy/CMPC-main/experiments/cmpc/diffusion')
  import evaluate_open_clip_similarity as official_clip
  official_clip.ARGS=SimpleNamespace(generated_manifest='shared inputs from this run protocol.json',batch_size=64,max_samples=0)
  clipdir=out/'clip';clipdir.mkdir()
  clipmodel,preprocess,_=official_clip.load_fixed_open_clip('ViT-B-32',device,clipdir)
  clip_features={}
  with torch.inference_mode():
   for start in range(0,len(paths),64):
    group=paths[start:start+64];tensors=[]
    for path in group:
     with Image.open(path) as im:tensors.append(preprocess(im.convert('RGB').resize((256,256),Image.Resampling.LANCZOS)))
    embeddings=torch.nn.functional.normalize(clipmodel.encode_image(torch.stack(tensors).to(device)).float(),dim=1).cpu().numpy()
    clip_features.update(zip(group,embeddings))
    if start%1024==0:print('CLIP_FEATURES',min(start+64,len(paths)),'/',len(paths),flush=True)
  np.savez_compressed(clipdir/'features.npz',paths=np.asarray(paths),features=np.stack([clip_features[p] for p in paths]))
  for method,rows in methods.items():
   clip_rows[method]=[dict(sample_index=int(r['sample_index']),identity_id=r['identity_id'],
      clip_cosine=float(np.dot(clip_features[r['generated_path']],clip_features[r['reference_path']])) if r['generation_status']=='ok' else None) for r in rows]
 all_id_rows=[dict(method=method,**r) for method,rows in results.items() for r in rows]
 with (out/'identity_metrics.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(all_id_rows[0]));writer.writeheader();writer.writerows(all_id_rows)
 merged=[]
 for method,rows in lpips_rows.items():merged.extend(dict(method=method,**r) for r in rows)
 with (out/'lpips_metrics.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(merged[0]));writer.writeheader();writer.writerows(merged)
 for method,rows in results.items():
  report={'generation_success':sum(r['generation_status']=='ok' for r in methods[method]),
          'generated_face_detected':int(sum(np.isfinite(feature_map[r['generated_path']]).all() for r in methods[method] if r['generation_status']=='ok')),
          'reference_face_detected':int(sum(np.isfinite(feature_map[r['reference_path']]).all() for r in canonical)),
          'recognizers':{},'lpips':summarize(lpips_rows[method],'lpips')}
  if clip_rows:report['clip_cosine']=summarize(clip_rows[method],'clip_cosine')
  for name in names:
   own=[r for r in rows if r['recognizer']==name]
   report['recognizers'][name]={}
   for key in ['paired_gt_cosine','crossvideo_id_r1','crossvideo_id_r5','samegender_correct_minus_wrong_margin']:
    valid=[{r['sample_index'] for r in rr if r['recognizer']==name and r[key] is not None} for rr in results.values()]
    common=set.intersection(*valid)
    report['recognizers'][name][key]={'own_valid':summarize(own,key),'common_valid':summarize(own,key,common)}
  summary['methods'][method]=report
 if clip_rows:
  all_clip=[dict(method=method,**r) for method,rows in clip_rows.items() for r in rows]
  with (out/'clip_metrics.csv').open('w',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=list(all_clip[0]));writer.writeheader();writer.writerows(all_clip)
 # Conditional paired identity-bootstrap deltas for the two new methods.
 if len(results)==2:
  a,b=list(results);rng=np.random.default_rng(20261207)
  for name in names:
   for key in ['paired_gt_cosine','crossvideo_id_r1','samegender_correct_minus_wrong_margin']:
    ma={r['sample_index']:r for r in results[a] if r['recognizer']==name and r[key] is not None}
    mb={r['sample_index']:r for r in results[b] if r['recognizer']==name and r[key] is not None}
    differences=defaultdict(list)
    for i in ma.keys()&mb.keys():differences[ma[i]['identity_id']].append(mb[i][key]-ma[i][key])
    values=np.asarray([np.mean(v) for v in differences.values()])
    if len(values):
     draws=values[rng.integers(0,len(values),(4000,len(values)))].mean(1)
     summary['paired_differences'][name+'/'+key]={'comparison':b+' minus '+a,'identities':len(values),
                                              'identity_macro_delta':float(values.mean()),'ci95':np.quantile(draws,[.025,.975]).tolist()}
 atomicj(out/'summary.json',summary)
 print(json.dumps(summary,ensure_ascii=False),flush=True)
 print('COMPLETE_EVALUATION',out,flush=True)

if __name__=='__main__':main()
