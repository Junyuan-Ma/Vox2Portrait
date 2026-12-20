from pathlib import Path
import json,hashlib
P=Path(__file__).resolve().parents[1];src=P/'preparation/input_snapshots/controlled_comparison_metrics.json';d=json.loads(src.read_text());O=P/'tables';ledger={}
def emit(name,header,cols,rows,caption,label,notes):
 t=['\\begin{table*}[t]','\\centering','\\small','\\setlength{\\tabcolsep}{4pt}','\\caption{'+caption+'}','\\label{'+label+'}','\\begin{tabular}{'+cols+'}',r'\toprule',header+r' \\',r'\midrule']
 t+=[' & '.join(map(str,row))+r' \\' for row in rows];t +=[r'\bottomrule',r'\end{tabular}',r'\par\vspace{2pt}',r'\begin{minipage}{\linewidth}\footnotesize '+notes+r'\end{minipage}',r'\end{table*}','']
 (O/(name+'.tex')).write_text('\n'.join(t));ledger[name]={'rows':rows,'caption':caption,'notes':notes}
labels=[('same_noise_same_id_different_voice','Same noise, same identity, different speech'),('same_noise_different_id_same_gender','Same noise, different identity, same gender'),('different_noise_same_audio','Different noise, same speech'),('different_noise_different_id','Different noise, different identity')]
rows=[]
for rec,lab in [('aligned_r50','R50'),('aligned_webface42m','WebFace42M')]:
 for key,description in labels:
  v=d['generated_pair_metrics']['controlled8'][rec][key];rows.append([description,lab,v['common_valid_pairs'],f"{v['before']:.4f}",f"{v['after']:.4f}"])
emit('tableS6_controlled_noise',r'Comparison & Recognizer & Image pairs & \shortstack{Base\\cosine} & \shortstack{Fine-tuned\\cosine}','llrrr',rows,'Generated-image similarity in the existing eight-person controlled experiment: two cross-video speech clips per person and two noise seeds, yielding 32 outputs per local checkpoint. Every speech substitution reconstructs the complete condition.','tab:controlled_noise','These are generated-to-generated face-feature cosines, not target-identity accuracy. Pair counts share identities and images and are not independent sample sizes. The selected eight-person cohort is not a random full-report population audit.')
rows=[]
for group,lab in [('controlled8','8-person controlled'),('heldout118','118-person selected')]:
 for rec,rlab in [('aligned_r50','R50'),('aligned_webface42m','WebFace42M')]:
  v=d['paired_metrics'][group][rec];c=v['paired_gt_cos'];r=v['retrieval_r1']
  rows.append([lab,rlab,c['n_queries'],f"{c['before']:.4f}",f"{c['after']:.4f}",f"{100*r['before']:.3f}",f"{100*r['after']:.3f}"])
emit('tableS7_selected_diagnostics',r'Cohort & Recognizer & Queries & \shortstack{Base\\GT cosine} & \shortstack{Fine-tuned\\GT cosine} & \shortstack{Base\\R@1 (\%)} & \shortstack{Fine-tuned\\R@1 (\%)}','llrrrrr',rows,'Existing selected-cohort correspondence diagnostics. The eight-person cohort uses two speech clips and two seeds; the 118-person cohort uses two clips per identity and one fixed seed (236 queries).','tab:selected_diagnostics','Historical gallery, noise and selection protocols differ from the full 10,413-pair table. These rows are supplementary and do not replace the main identity-macro/common-valid results. The archival name heldout118 does not imply a new blind report set.')
rows=[]
for group,lab in [('controlled8','8-person controlled'),('heldout118','118-person selected')]:
 for rec,rlab in [('aligned_r50','R50'),('aligned_webface42m','WebFace42M')]:
  v=d['real_face_positive_control'][group][rec];rows.append([lab,rlab,f"{100*v['retrieval_r1']:.3f}",f"{100*v['retrieval_r5']:.3f}"])
emit('tableS8_real_face_control',r'Cohort & Recognizer & Real-face R@1 (\%) & Real-face R@5 (\%)','llrr',rows,'Cached real-face positive controls under the corresponding selected diagnostic protocols.','tab:real_face_control','The queries are real reference faces rather than generated outputs. The gallery excludes the query source video for the correct identity under the archived diagnostic protocol. These controls verify discrimination within these selected cohorts, not population calibration or generator performance.')
(P/'preparation/diagnostic_table_data.json').write_text(json.dumps({'source':str(src),'sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'tables':ledger,'selected_lpips':{k:d['paired_metrics'][k]['lpips_to_gt'] for k in ['controlled8','heldout118']}},ensure_ascii=False,indent=2)+'\n')
print('Diagnostic tables added from existing JSON.')
