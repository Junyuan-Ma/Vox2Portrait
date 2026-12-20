"""Frozen offline portrait attributes. No biological age labels are assumed."""
import csv,json,sys,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
import cv2,onnxruntime as ort
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from evaluate_new import sha,atomicj,summarize
from insightface.model_zoo.attribute import Attribute
from insightface.app.common import Face
B=Path(__file__).resolve().parent.parent;OUT=Path(__file__).resolve().parent
MODEL=Path('/home/mjy/.insightface/models/buffalo_l/genderage.onnx')
def read(path):
 with path.open(newline='') as f:return list(csv.DictReader(f))
def main():
 cv2.setNumThreads(1)
 opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
 session=ort.InferenceSession(str(MODEL),sess_options=opt,providers=['CPUExecutionProvider'])
 model=Attribute(str(MODEL),session)
 atomicj(OUT/'attribute_protocol.json',dict(model=str(MODEL),sha256=sha(MODEL),provider='CPUExecutionProvider',implementation='insightface.model_zoo.attribute.Attribute.get',input_mean=model.input_mean,input_std=model.input_std,input_size=model.input_size,preprocess='RGB256 Pillow Lanczos then BGR; common SCRFD selected bbox; official bbox center 1.5x crop',sex_mapping={'0':'female','1':'male'},age='int(round(raw_output[2]*100)), image estimate only; no actual chronological age test labels',aggregate='report pair micro and identity macro; comparisons also restricted to all-method common valid',comparison='three methods same image scorer; archived current-model audible PCM equivalence unverified'))
 canonical=read(B/'test_manifest.csv');methods={m:read(B/'runs/full'/m/'generated_manifest.csv') for m in ['cmu_voice2face','face_from_voice_ast']}
 methods['current_arcface_52337']=read(Path('/home/mjy/CMPC-main/experiments/cmpc/diffusion/gen_test_results/arcface_final_52337_test_20261205/generated_manifest.csv'))
 methods['diffusion_base5']=read(Path('/home/mjy/CMPC-main/experiments/cmpc/diffusion/gen_results/train_1120_diffusion_fixed_condition_lpips0.01_5epoch/generated_manifest.csv'))
 for r in methods['diffusion_base5']:r['generated_path']=str(Path('/home/mjy/CMPC-main')/r['generated_path'])
 details={r['path']:r for r in json.loads((B/'evaluation/full_shared_20261207/image_records.json').read_text())}
 cachefile=OUT/'attribute_predictions.jsonl';cache={}
 if cachefile.exists():
  for l in cachefile.read_text().splitlines():
   r=json.loads(l);cache[r['path']]=r
 def infer(paths):
  started=time.monotonic()
  with cachefile.open('a') as f:
   for i,p in enumerate(paths):
    if p in cache:continue
    d=details[p];r={'path':p,'image_sha256':sha(p),'detector_status':d['status'],'sex':None,'age':None}
    if d['status']=='ok':
     with Image.open(p) as im:rgb=np.asarray(im.convert('RGB').resize((256,256),Image.Resampling.LANCZOS))
     face=Face(bbox=np.asarray(d['selected_box'][:4],np.float32))
     sex,age=model.get(rgb[:,:,::-1].copy(),face)
     r.update(sex=int(sex),age=int(age))
    cache[p]=r;f.write(json.dumps(r)+'\n')
    if i%512==0:f.flush();print('ATTRIBUTES',i,'/',len(paths),'cached',len(cache),'seconds',round(time.monotonic()-started,1),flush=True)
 infer(sorted(details))
 pending=OUT/'current_scoring/image_records.json'
 while not pending.exists():print('WAIT_CURRENT_IMAGE_RECORDS',flush=True);time.sleep(10)
 details.update({r['path']:r for r in json.loads(pending.read_text())});infer(sorted(details))
 pending=OUT/'base5_scoring/image_records.json'
 while not pending.exists():print('WAIT_BASE5_IMAGE_RECORDS',flush=True);time.sleep(10)
 details.update({r['path']:r for r in json.loads(pending.read_text())});infer(sorted(details))
 gtrows=[]
 for t in canonical:
  gt=cache[t['reference_path']];known=1 if t['metadata_sex']=='m' else 0
  gtrows.append(dict(sample_index=int(t['sample_index']),identity_id=t['identity_id'],sex_metadata_accuracy=None if gt['sex'] is None else float(gt['sex']==known)))
 rows=[]
 for method,rr in methods.items():
  assert len(rr)==len(canonical)
  for r,t in zip(rr,canonical):
   assert all(r[k]==t[k] for k in ['sample_index','identity_id','reference_path','source_video'])
   g=cache[r['generated_path']];gt=cache[t['reference_path']];known=1 if t['metadata_sex']=='m' else 0
   paired=g['sex'] is not None and gt['sex'] is not None
   rows.append(dict(method=method,sample_index=int(t['sample_index']),identity_id=t['identity_id'],metadata_sex=t['metadata_sex'],generated_sex=g['sex'],reference_estimated_sex=gt['sex'],generated_estimated_age=g['age'],reference_estimated_age=gt['age'],sex_metadata_accuracy=None if g['sex'] is None else float(g['sex']==known),sex_gt_estimate_consistency=None if not paired else float(g['sex']==gt['sex']),age_estimate_absolute_difference=None if not paired else abs(g['age']-gt['age']),age_estimate_within10=None if not paired else float(abs(g['age']-gt['age'])<=10)))
 with (OUT/'attribute_metrics.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 keys=['sex_metadata_accuracy','sex_gt_estimate_consistency','age_estimate_absolute_difference','age_estimate_within10'];summary={'GT_sex_estimator_accuracy':summarize(gtrows,'sex_metadata_accuracy'),'methods':{}}
 for method in methods:
  rr=[r for r in rows if r['method']==method];summary['methods'][method]={}
  for key in keys:
   sets=[{r['sample_index'] for r in rows if r['method']==m and r[key] is not None} for m in methods];common=set.intersection(*sets)
   summary['methods'][method][key]={'own_valid':summarize(rr,key),'common_valid':summarize(rr,key,common)}
 atomicj(OUT/'attribute_summary.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
