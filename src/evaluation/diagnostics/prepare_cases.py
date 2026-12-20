import csv,json
from pathlib import Path
root=Path(__file__).resolve().parent;project=Path('/home/mjy/CMPC-main');diff=project/'experiments/cmpc/diffusion'
source=project/'experiments/cmpc/manifest_repair_20261116/full_repair_v1/manifest.repaired.csv'
with source.open() as stream:test=[r for r in csv.DictReader(stream) if r['split']=='test']
lookup={(r['identity_id'],r['source_video'],r['frame_path']):r for r in test}
controlled=json.loads(Path('/home/mjy/work_log/voice2face_diagnostics_20261201_fixed5/generation.json').read_text())['records'][:16]
selection=json.loads(Path('/home/mjy/work_log/arcface_teacher_check_20261202/selection.json').read_text())
with Path('/home/mjy/voxceleb2_full/vox2_meta.csv').open(encoding='utf-8-sig') as stream:gender={r['VoxCeleb2 ID '].strip():r['Gender '].strip() for r in csv.DictReader(stream)}
cases=[]
for seed in [1701,2903]:
 for r in controlled:
  key=(r['identity_id'],r['source_video'],r['reference_path']);s=lookup[key]
  assert s['audio_path']==r['audio_path']
  cases.append(dict(suite='controlled8',identity_id=r['identity_id'],source_video=r['source_video'],audio_path=r['audio_path'],reference_path=r['reference_path'],voice_index=r['voice_index'],seed=seed,gender=gender[r['identity_id']]))
for i,r in enumerate(selection):
 s=lookup[(r['identity_id'],r['source_video'],r['reference_path'])]
 cases.append(dict(suite='heldout118',identity_id=r['identity_id'],source_video=r['source_video'],audio_path=s['audio_path'],reference_path=r['reference_path'],voice_index=i%2+1,seed=1701,gender=gender[r['identity_id']]))
assert len(selection)==236 and len({r['identity_id'] for r in selection})==118
for i in range(0,236,2):assert selection[i]['identity_id']==selection[i+1]['identity_id'] and Path(selection[i]['source_video']).parent.name!=Path(selection[i+1]['source_video']).parent.name
for i,r in enumerate(cases):r['case_index']=i
(root/'cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2)+'\n')
(root/'selection_protocol.json').write_text(json.dumps({'test_rows':len(test),'controlled':{'identities':8,'cross_video_clips_per_id':2,'noise_seeds':[1701,2903],'cases':32},'heldout':{'identities':118,'cross_video_clips_per_id':2,'noise_seeds':[1701],'cases':236},'case_count_per_model':len(cases),'selection_preexisting':'20261202 strict-cross-YouTube teacher-check selection; fixed before this finetune completed; inherited historical detection-valid subset; not a random full-data audit','GT_is_generation_condition':False,'scope':'Diagnostic subset, not full10413 benchmark'},indent=2)+'\n')
print('Selected',len(cases),'cases/model;118 held-out IDs, plus original8-ID controls')
