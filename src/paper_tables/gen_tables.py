"""Export tables from original JSON/CSV and effective training logs; never run evaluation."""
from pathlib import Path
import json,csv,re,hashlib,yaml
P=Path(__file__).resolve().parents[2];O=P/'paper/tables';O.mkdir(exist_ok=True)
Q=P/'experiments/cmpc_unet_quality_20261218'
def source(path):
 path=Path(path)
 if path.exists():return path
 manifest=json.loads((P/'paper/preparation/input_snapshot_manifest.json').read_text())
 for entry in manifest:
  if entry['original_path']==str(path):return P/'paper'/entry['snapshot']
 raise FileNotFoundError(path)

summary=source('/home/mjy/work_log/baseline_evaluation_20261207/current_comparison_20261207/comparison_summary.json')
q=json.loads((Q/'metrics.json').read_text())['metrics'];d=json.loads(summary.read_text());m=d['methods']
methods=['diffusion_base5','current_arcface_52337','cmu_voice2face','face_from_voice_ast','voice2visage_random_mask']
labels=['Vox2Portrait (base)','Vox2Portrait (fine-tuned)','CMU reference','AST reference','V2V native arm$^{*}$']
# Compact stage names are defined once in the supplement; experiment keys stay unchanged.
supp_labels=['Base','Fine-tuned']+labels[2:]
audit=json.loads((Q/'asset_audit.json').read_text())
# Native resolutions are bound to saved configurations / audited generation protocols.
basecfg=source('/home/mjy/CMPC-main/experiments/cmpc/diffusion/config_diffusion_fixed_condition_20261120.yaml');finalcfg=source('/home/mjy/CMPC-main/experiments/cmpc/diffusion/config_diffusion_fixed_condition_arcface_20261120.yaml')
configs=[yaml.safe_load(basecfg.read_text()),yaml.safe_load(finalcfg.read_text())]
res=[configs[0]['data']['image_size'],configs[1]['data']['image_size'],audit['run_protocols']['cmu_voice2face']['resolution'],audit['run_protocols']['face_from_voice_ast']['resolution'],256]
ledger={'metric_sources':[str(Q/'metrics.json'),str(summary),str(Q/'source_filtered_sensitivity.json')],'tables':{}}
def emit(name,cols,header,rows,caption,label,wide=False,notes='',small=True,group_break_after=None):
 env='table*' if wide else 'table'
 t=[f'\\begin{{{env}}}[t]','\\centering',r'\small' if small else '',r'\setlength{\tabcolsep}{4pt}',f'\\caption{{{caption}}}',f'\\label{{{label}}}',f'\\begin{{tabular}}{{{cols}}}',r'\toprule',header+r' \\',r'\midrule']
 for i,row in enumerate(rows):
  t.append(' & '.join(str(x) for x in row)+r' \\')
  if group_break_after==i+1:t.append(r'\midrule')
 t += [r'\bottomrule',r'\end{tabular}']
 if notes:t += [r'\par\vspace{2pt}',r'\begin{minipage}{\linewidth}\footnotesize '+notes+r'\end{minipage}']
 t += [f'\\end{{{env}}}','']
 (O/(name+'.tex')).write_text('\n'.join(t));ledger['tables'][name]={'rows':rows,'caption':caption,'notes':notes}
rows=[]
for i,(key,lab) in enumerate(zip(methods,labels)):
 v=q[key];paired=m.get(key)
 rows.append([lab,f'{res[i]} $\\times$ {res[i]}',f"{v['fid']:.2f}",f"{v['kid_x1000_mean']:.2f} $\\pm$ {v['kid_x1000_subset_std']:.2f}",f"{paired['lpips']['identity_macro']:.4f}" if paired else '--',f"{paired['clip_cosine']['identity_macro']:.4f}" if paired else '--'])
emit('table1_quality','lrrrrr',r'Method / stage & \shortstack{Native resolution\\(pixels)} & FID $\downarrow$ & KID $\times 1000\downarrow$ & LPIPS $\downarrow$ & CLIP $\uparrow$',rows,'Image-distribution and paired-image measurements on the fixed, repeatedly consulted report set (10,413 pairs; 118 identities). Vox2Portrait (base) is the five-epoch checkpoint; Vox2Portrait (fine-tuned) continues it for one additional epoch. Common image scoring is applied to archived outputs. Below the separator, public checkpoints are transfer references with different training, audio and sampling protocols, rather than an equal-data model ranking.','tab:quality',wide=True,notes=r'FID/KID use all images, RGB 256 Lanczos and the torch-fidelity 0.3.0 TF-compatible Inception extractor. KID: 100 subsets of 1,000; $\pm$ is subset Monte Carlo SD, not a population confidence interval. LPIPS/CLIP are identity-macro paired metrics; both worsen after fine-tuning. $^{*}$V2V uses random training-donor masks and its native sampling/audio arm; matching paired metrics are unmeasured.',group_break_after=2)
identity=[]
for key,lab in zip(methods[:4],labels[:4]):
 display=lab.replace('Vox2Portrait (',r'\shortstack[l]{Vox2Portrait\\(')+'}' if lab.startswith('Vox2Portrait (') else lab
 identity.append([display]+[f"{100*m[key][rec]['crossvideo_id_r1']['common_valid']['identity_macro']:.3f}" for rec in ['aligned_r50','aligned_webface42m']])
ci=[]
for rec,lab in [('aligned_r50','R50'),('aligned_webface42m','WebFace42M')]:
 v=d['paired_identity_bootstrap'][f'current_arcface_52337_minus_diffusion_base5/{rec}/crossvideo_id_r1']
 ci.append(f"{lab}: $+{100*v['identity_macro_delta']:.5f}$ pp, 95\\% CI $[{100*v['ci95'][0]:.5f},+{100*v['ci95'][1]:.5f}]$")
emit('table2_identity','lrr',r'Method / stage & \shortstack{R50\\R@1 (\%)} & \shortstack{WebFace42M\\R@1 (\%)}',identity,'Speaker correspondence on 10,413 all-four common-valid report pairs (118 identities), using identity-macro means. R50 and WebFace42M both operate on aligned faces. Stage definitions and transfer-reference scope follow Table~\\ref{tab:quality}.','tab:identity',notes=r'Real-face identity prototypes exclude the query source-video from every identity gallery. Fine-tuned minus base paired identity-bootstrap differences: '+('; '.join(ci))+r'. Both intervals include zero; improvement is not established. Bootstrap: 4,000 identity resamples, seed 20261207, conditional on archived outputs/gallery. CMU/AST have higher retrieval scores within the transfer-reference scope.',group_break_after=2)
f=json.loads((Q/'source_filtered_sensitivity.json').read_text());sen=[]
for cohort in ['Full report','Source-filtered','Speaker-balanced']:
 for key,lab in zip(methods[:2],supp_labels[:2]):
  if cohort=='Full report':v=q[key];n=v['samples'];kid=v['kid_mean'];sd=v['kid_subset_std'];fid=v['fid'];sub=1000
  elif cohort=='Source-filtered':v=f['metrics'][key];n=v['samples'];kid=v['kid_mean'];sd=v['kid_subset_std'];fid=v['fid'];sub=1000
  else:v=q[key]['identity_balanced'];n=v['samples'];kid=v['kid_mean'];sd=v['kid_subset_std'];fid=None;sub=500
  sen.append([cohort,lab,f'{n:,}',str(sub),f'{fid:.3f}' if fid is not None else '--',f'{1000*kid:.3f} $\\pm$ {1000*sd:.3f}'])
emit('tableS1_sensitivity','llrrrr',r'Cohort & Stage & $n$ & KID subset & FID & KID $\times1000$',sen,'Retrospective local-stage sensitivity measurements. The filtered cohort removes 109 pairs sharing source-video IDs with local paired training, leaving 10,304 pairs and all 118 identities. The balanced sample fixes eight images per identity (944 total).','tab:sensitivity',wide=True,notes=r'KID uses 100 subsets; subset sizes differ as shown. $\pm$ denotes subset SD. Balanced FID was not measured. These checks preserve the observed local direction in the specified cohorts; they are not independent blind tests or general robustness guarantees.')
attrs=[]
for key,lab in zip(methods[:4],supp_labels[:4]):
 a=m[key]['attributes'];attrs.append([lab,f"{100*a['sex_metadata_accuracy']['common_valid']['identity_macro']:.2f}",f"{100*a['sex_gt_estimate_consistency']['common_valid']['identity_macro']:.2f}",f"{a['age_estimate_absolute_difference']['common_valid']['identity_macro']:.3f}"])
emit('tableS2_attributes_full','lrrr',r'Method & \shortstack{Estimated gender\\vs. metadata (\%)} & \shortstack{Estimated gender\\vs. GT estimate (\%)} & \shortstack{Mean absolute age-estimate\\difference (years)}',attrs,'Full-report frozen InsightFace attribute proxies, identity-macro aggregation over 118 identities. Metadata agreement uses 10,413 rows; GT-estimate agreement and age differences use 10,408 common-valid pairs.','tab:attributes_full',wide=True,notes='Gender columns report agreement of the generated-image estimated gender with metadata labels or with the GT-image gender estimate. The age column is the mean absolute difference between generated- and GT-image age estimates (years), not true-age error. After fine-tuning, gender agreement declines and absolute age-estimate differences increase relative to base.')
facepp=source('/home/mjy/work_log/baseline_evaluation_20261207/facepp_comparison_20261207/completed_statistics_20261207/complete_models_common_comparison.csv')
a=list(csv.DictReader(facepp.open(encoding='utf-8-sig')))
face=[]
for row in a[:2]:
 lab=supp_labels[methods.index(row['method'])]
 face.append([lab,f"{100*float(row['gender_metadata_accuracy_pair_mean']):.2f}",f"{100*float(row['gender_match_pair_mean']):.2f}",f"{float(row['age_estimate_absolute_difference_pair_mean']):.3f}"])
emit('tableS3_attributes_facepp','lrrr',r'Stage & \shortstack{Estimated gender\\vs. metadata (\%)} & \shortstack{Estimated gender\\vs. GT estimate (\%)} & \shortstack{Mean absolute age-estimate\\difference (years)}',face,'Separate Face++ cohort: 994 common pairs from 100 identities, using pair means. These local-stage results must not be pooled with Table~\\ref{tab:attributes_full}.','tab:attributes_facepp',wide=True,notes='Gender columns compare the generated-image estimated gender with metadata labels or the GT-image gender estimate. The age column is the mean absolute difference between generated- and GT-image age estimates (years), not true-age error. Cached API results are reused. The historical Voice2Visage Face++ group has a different output/mask protocol from the current random-mask quality arm and is therefore omitted from the current comparison.')
logs=[Path('/home/mjy/CMPC-main/experiments/cmpc/log_diffusion_train_log/log_1120_diffusion_fixed_condition_continue5.log'),Path('/home/mjy/CMPC-main/experiments/cmpc/log_diffusion_train_log/log_1130_diffusion_fixed_condition_arcface_ddp2.log')]
recipe=[]
logs=[source(x) for x in logs]
for cfg,log,lab in zip(configs,logs,supp_labels[:2]):
 txt=log.read_text();epochs,steps=re.search(r'Resolved training schedule: mode=epochs epochs=(\d+).*total_steps=(\d+)',txt).groups();batch=re.search(r'global_batch=(\d+)',txt).group(1);warm=re.search(r"'identity_warmup_steps': (\d+)",txt).group(1)
 recipe.append([lab,epochs,f'{int(steps):,}',batch,str(cfg['training']['lr']),str(cfg['training']['lpips_loss_weight']),str(cfg['training']['identity_loss_weight']),warm])
emit('tableS4_training','lrrrrrrr',r'Stage & Epochs & Updates & Global batch & LR & LPIPS wt. & ID wt. & ID warmup',recipe,'Executed local generator training recipe, from runtime logs and stage configurations. Fine-tuning starts from the five-epoch base checkpoint with a fresh optimizer; schedules and batch sizes change, preventing an isolated identity-loss causal interpretation.','tab:training',wide=True,notes='CMPC, the bank and VAE are frozen. Prototype/instance softmax temperature 0.2; training-only instance-condition dropout 0.35. The identity term is cosine distance in a frozen face-embedding space, not the ArcFace classification objective. Sampling is 100-step DDIM with eta 0, three-channel 64x64 latent and scale 0.058.')
# Full correspondence detail remains supplementary rather than replacing the main table.
retrieval=[]
for key,lab in zip(methods[:4],supp_labels[:4]):
 for rec,rec_lab in [('aligned_r50','Aligned R50'),('aligned_webface42m','Aligned WebFace42M')]:
  v=m[key][rec]
  retrieval.append([lab,rec_lab,f"{v['paired_gt_cosine']['common_valid']['identity_macro']:.5f}",f"{100*v['crossvideo_id_r1']['common_valid']['identity_macro']:.3f}",f"{100*v['crossvideo_id_r5']['common_valid']['identity_macro']:.3f}",f"{v['samegender_correct_minus_wrong_margin']['common_valid']['identity_macro']:.5f}"])
emit('tableS5_retrieval_full','llrrrr',r'Method & Recognizer & Paired cosine & R@1 (\%) & R@5 (\%) & Same-gender margin',retrieval,'Full correspondence metrics, identity-macro means on the four-method common-valid report set (118 identities). Paired-GT cosine has 10,408 valid pairs; retrieval and same-gender margins have 10,413.','tab:retrieval_full',wide=True,notes='Paired cosine compares each generated-image embedding with its paired GT-image embedding. Retrieval and margins use source-video-excluded real-face identity prototypes. The same-gender margin is correct-identity cosine minus the mean cosine of wrong identities with the same metadata gender. Cosines and margins are not accuracy. Public-reference native protocols differ. The main identity table retains both local R@1 difference intervals; detailed bootstrap results remain in the source JSON.')
# Preserve non-rounded numbers and every table row, with input hashes.
ledger['additional_sources']=[str(facepp),str(basecfg),str(finalcfg)]+list(map(str,logs))
ledger['source_sha256']={str(x):hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in ledger['metric_sources']+ledger['additional_sources']}
(P/'paper/preparation/table_data.json').write_text(json.dumps(ledger,ensure_ascii=False,indent=2)+'\n')
print('Seven source-bound LaTeX tables and data/provenance ledger written.')
