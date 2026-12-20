import csv,json,sys,hashlib
from pathlib import Path
from collections import defaultdict
from zipfile import ZipFile
import numpy as np
O=Path(__file__).resolve().parent;B=O.parent
sys.path.insert(0,str(B))
from evaluate_new import sha,atomicj,summarize
METHODS=['diffusion_base5','current_arcface_52337','cmu_voice2face','face_from_voice_ast']
LABELS={'diffusion_base5':'你的原始5轮扩散','current_arcface_52337':'你的ArcFace微调扩散','cmu_voice2face':'CMU Voice2Face','face_from_voice_ast':'Face From Voice AST'}
def read(p):
 with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def cast(rows,keys):
 for r in rows:
  r['sample_index']=int(r['sample_index'])
  for k in keys:r[k]=float(r[k]) if r.get(k) not in ['',None] else None
 return rows
keys=['paired_gt_cosine','crossvideo_id_r1','crossvideo_id_r5','samegender_correct_minus_wrong_margin']
dirs=[B/'evaluation/full_shared_20261207',O/'base5_scoring',O/'current_scoring']
rows=cast(sum([read(p/'identity_metrics.csv') for p in dirs],[]),keys)
assert len(rows)==10413*4*2
assert len({(r['method'],r['recognizer'],r['sample_index']) for r in rows})==len(rows)
summary={'date_utc':'2026-12-07','expected_samples':10413,'identities':118,'comparison_scope':'Same test pairs and image scoring; archived diffusion audible PCM equivalence to new baselines NOT verified. Not strict shared-input model ranking.','aggregation':'identity macro on all-four common-valid per metric; pair micro also reported','methods':{m:{} for m in METHODS}}
for rec in ['aligned_r50','aligned_webface42m']:
 for key in keys:
  sets=[{r['sample_index'] for r in rows if r['method']==m and r['recognizer']==rec and r[key] is not None} for m in METHODS];common=set.intersection(*sets)
  for m in METHODS:
   rr=[r for r in rows if r['method']==m and r['recognizer']==rec]
   summary['methods'][m].setdefault(rec,{})[key]={'own_valid':summarize(rr,key),'common_valid':summarize(rr,key,common)}
for filename,key in [('lpips_metrics.csv','lpips'),('clip_metrics.csv','clip_cosine')]:
 rr=cast(sum([read(p/filename) for p in dirs],[]),[key]);assert len(rr)==10413*4
 common=set.intersection(*[{r['sample_index'] for r in rr if r['method']==m and r[key] is not None} for m in METHODS])
 for m in METHODS:summary['methods'][m][key]=summarize([r for r in rr if r['method']==m],key,common)
attrs=json.loads((O/'attribute_summary.json').read_text());assert set(attrs['methods'])==set(METHODS)
attrkeys=['sex_metadata_accuracy','sex_gt_estimate_consistency','age_estimate_absolute_difference','age_estimate_within10']
attrrows=cast(read(O/'attribute_metrics.csv'),attrkeys)
for m in METHODS:
 summary['methods'][m]['attributes']=attrs['methods'][m]
 rr=[r for r in attrrows if r['method']==m and r['sex_metadata_accuracy'] is not None]
 recalls={sex:float(np.mean([r['sex_metadata_accuracy'] for r in rr if r['metadata_sex']==sex])) for sex in ['f','m']}
 summary['methods'][m]['attributes']['metadata_sex_recall']=recalls
 summary['methods'][m]['attributes']['metadata_sex_balanced_accuracy']=float(np.mean(list(recalls.values())))
summary['GT_sex_estimator_accuracy']=attrs['GT_sex_estimator_accuracy']
# Conditional paired bootstrap over identities; scoring comparison only.
rng=np.random.default_rng(20261207);deltas={}
for a,b in [('diffusion_base5','cmu_voice2face'),('diffusion_base5','face_from_voice_ast'),('diffusion_base5','current_arcface_52337')]:
 for rec in ['aligned_r50','aligned_webface42m']:
  for key in ['paired_gt_cosine','crossvideo_id_r1']:
   aa={r['sample_index']:r for r in rows if r['method']==a and r['recognizer']==rec and r[key] is not None};bb={r['sample_index']:r for r in rows if r['method']==b and r['recognizer']==rec and r[key] is not None};byid=defaultdict(list)
   for i in aa.keys()&bb.keys():byid[aa[i]['identity_id']].append(bb[i][key]-aa[i][key])
   v=np.asarray([np.mean(x) for x in byid.values()]);draw=v[rng.integers(0,len(v),(4000,len(v)))].mean(1)
   deltas[f'{b}_minus_{a}/{rec}/{key}']={'identity_macro_delta':float(v.mean()),'ci95':np.quantile(draw,[.025,.975]).tolist()}
summary['paired_identity_bootstrap']=deltas
atomicj(O/'comparison_summary.json',summary)
flat=[]
for m in METHODS:
 r={'method':m,'label':LABELS[m],'expected_samples':10413,'identities':118}
 for rec in ['aligned_r50','aligned_webface42m']:
  for key in keys:
   for stat,v in summary['methods'][m][rec][key]['common_valid'].items():r[f'{rec}_{key}_{stat}']=v
 for key in ['lpips','clip_cosine']:
  for stat,v in summary['methods'][m][key].items():r[f'{key}_{stat}']=v
 for key in attrkeys:
  for stat,v in summary['methods'][m]['attributes'][key]['common_valid'].items():r[f'{key}_{stat}']=v
 r['metadata_sex_balanced_accuracy']=summary['methods'][m]['attributes']['metadata_sex_balanced_accuracy'];flat.append(r)
with (O/'diffusion_vs_baselines_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
# Chinese Word supplement, deliberately excluding voice attribute-head scores.
sys.path.insert(0,'/tmp/cmpc_feishu_doc_deps_20261119')
from docx import Document
from docx.shared import Cm,Pt
from docx.oxml.ns import qn
D=Document();sec=D.sections[0];sec.top_margin=sec.bottom_margin=Cm(1.8);sec.left_margin=sec.right_margin=Cm(1.6)
for name in ['Normal','Title','Heading 1','Heading 2']:
 style=D.styles[name];style.font.name='Calibri';style.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Droid Sans Fallback')
D.styles['Normal'].font.size=Pt(10)
def p(t):D.add_paragraph(t)
def table(headers,data):
 t=D.add_table(rows=1,cols=len(headers));t.style='Light Shading Accent 1'
 for c,v in zip(t.rows[0].cells,headers):c.text=str(v)
 for row in data:
  for c,v in zip(t.add_row().cells,row):c.text=str(v)
 for row in t.rows:
  for cell in row.cells:
   for pp in cell.paragraphs:
    for run in pp.runs:run.font.size=Pt(9)
def v(m,rec,key):return summary['methods'][m][rec][key]['common_valid']['identity_macro']
def av(m,key):return summary['methods'][m]['attributes'][key]['common_valid']['identity_macro']
def pc(x):return f'{x*100:.2f}%'
def f4(x):return f'{x:.4f}'
D.add_heading('扩散生成模型与公开作者权重基线对比',0)
p('2026-12-07 UTC｜同一 VoxCeleb2 10,413 对、118 人｜本报告只比较生成肖像，不使用语音年龄/性别分类头的成绩。')
p('你的原始模型是 fixed-condition + LPIPS 5轮、snapshot130840；微调版本是 ArcFace ID损失0.01、snapshot52337。两者使用已保存的100步、eta=0测试生成图，重新执行本轮图像评分。CMU和AST使用本轮从官方仓库取得的作者权重生成结果。各项以四方法共同有效样本的人物宏平均为主，逐样本均值和分母保存在CSV。')
p('本轮观察：你的原始扩散在配对LPIPS、CLIP上优于两个公开基线，但身份余弦及跨视频检索低于它们。AST的肖像性别与估计年龄一致性最好。ArcFace微调相对原始扩散的身份增量很小，人物配对bootstrap的95%区间包含零，尚无明确提升证据；LPIPS、CLIP与肖像属性的点估计有所下降。以上仅为统一评分结果的观察。')
D.add_heading('身份与配对感知指标',1)
for rec in ['aligned_r50','aligned_webface42m']:
 p('识别器：'+rec)
 table(['生成模型','GT余弦↑','跨视频R@1↑','R@5↑','同性别间隔↑'],[[LABELS[m],f4(v(m,rec,'paired_gt_cosine')),pc(v(m,rec,'crossvideo_id_r1')),pc(v(m,rec,'crossvideo_id_r5')),f4(v(m,rec,'samegender_correct_minus_wrong_margin'))] for m in METHODS])
table(['生成模型','LPIPS↓','CLIP余弦↑'],[[LABELS[m],f4(summary['methods'][m]['lpips']['identity_macro']),f4(summary['methods'][m]['clip_cosine']['identity_macro'])] for m in METHODS])
p('余弦和CLIP不是准确率。LPIPS是与对应真实图像的感知距离，不能单独代表自然度；CLIP也不能证明身份还原。身份检索图库为118人的真实脸原型，逐查询排除原YouTube视频。同性别间隔是正确身份原型得分减去同性别其他身份原型平均得分。')
D.add_page_break();D.add_heading('生成肖像的年龄和性别',1)
p('统一使用本机 InsightFace buffalo_l/genderage.onnx 的离线图像属性估计器。所有真实图和生成图统一RGB256 Lanczos，同一SCRFD检测框；按官方Attribute.get的1.5倍框裁剪和归一化进行属性预测。未调用Face++，未将旧Face++分数与本轮分数混合。')
table(['生成模型','性别对元数据↑','性别对GT估计↑','估计年龄差↓','年龄差≤10↑'],[[LABELS[m],pc(av(m,'sex_metadata_accuracy')),pc(av(m,'sex_gt_estimate_consistency')),f'{av(m,"age_estimate_absolute_difference"):.2f}岁',pc(av(m,'age_estimate_within10'))] for m in METHODS])
p('“性别对元数据”将生成图预测性别与VoxCeleb2元数据比较；“性别对GT估计”比较同一模型对生成图和对应真实图的预测。测试集未提供本轮可用的真实年龄标签，因此“估计年龄差”是两张图的估计年龄绝对差，不能称为真实年龄MAE。年龄差≤10也是图像估计之间的一致率。')
p(f"属性估计器对真实GT的元数据性别准确率：逐样本 {pc(summary['GT_sex_estimator_accuracy']['pair_mean'])}，人物宏平均 {pc(summary['GT_sex_estimator_accuracy']['identity_macro'])}，有效 {summary['GT_sex_estimator_accuracy']['valid']}/10413。这个阳性对照说明评估器自身也有误差。")
table(['生成模型','性别平衡准确率','女性召回','男性召回'],[[LABELS[m],pc(summary['methods'][m]['attributes']['metadata_sex_balanced_accuracy']),pc(summary['methods'][m]['attributes']['metadata_sex_recall']['f']),pc(summary['methods'][m]['attributes']['metadata_sex_recall']['m'])] for m in METHODS])
p('此处平衡准确率按女性/男性逐样本召回各占50%计算；与上表人物宏平均是不同聚合口径。')
D.add_heading('可比性与解释边界',1)
p('本次四方法使用相同测试配对、图像尺寸、检测器、对齐、识别器、LPIPS与CLIP权重，属性模型也完全一致。两种新基线逐样本共享同一5.12秒PCM；历史扩散输出来自原生fbank，尚未证明与新基线的可听窗口逐字节一致。因此本表应标为“同测试配对、统一图像评分的补充对比”，不能标为已经完成严格同输入的模型排名。')
p('CMU与AST的预训练身份重叠仍有未决项，不能由此声称严格未见身份泛化。微调版本使用的R50与ArcFace训练损失可能相关，独立WebFace42M结果应同时参考。统一评估不能消除训练数据、输出分辨率或身份先验差异。未对本轮生成结果另加PISA-SR。')
p('你的旧5轮Face++抽样结果是998条有效、性别一致率94.99%、估计年龄差9.28岁（100人抽样）；与本轮离线属性模型、全量口径不同，只能作为历史记录。后续年龄/性别分类头训练成绩不在本报告中。')
D.add_heading('有效样本与复核文件',1)
for m in METHODS:
 p(LABELS[m]+f"：身份配对余弦共同有效 {summary['methods'][m]['aligned_r50']['paired_gt_cosine']['common_valid']['valid']}；R@1共同有效 {summary['methods'][m]['aligned_r50']['crossvideo_id_r1']['common_valid']['valid']}；年龄差共同有效 {summary['methods'][m]['attributes']['age_estimate_absolute_difference']['common_valid']['valid']}。")
p('diffusion_vs_baselines_metrics.csv：四模型同口径汇总；comparison_summary.json：分母、逐样本/人物均值和配对bootstrap；attribute_metrics.csv与attribute_predictions.jsonl：生成图/GT属性逐条输出；attribute_protocol.json：模型SHA与预处理；base5_scoring/、current_scoring/：重新评分完整记录。旧new_metrics.csv保留原始两基线结果。')
report=O/'扩散模型与新基线_身份年龄性别对比_20261207.docx';D.save(report)
with ZipFile(report) as z:assert z.testzip() is None
atomicj(O/'verification.json',{'methods':METHODS,'identity_metric_rows':len(rows),'attribute_metric_rows':len(attrrows),'all_method_sample_counts':{m:sum(r['method']==m for r in attrrows) for m in METHODS},'test_manifest_sha256':sha(B/'test_manifest.csv'),'summary_sha256':sha(O/'comparison_summary.json'),'report_sha256':sha(report),'scoring_sources':{str(p):sha(p/'protocol.json') for p in dirs},'attribute_protocol_sha256':sha(O/'attribute_protocol.json'),'word_zip_crc':'passed'})
print(json.dumps(summary,ensure_ascii=False),flush=True);print(report,flush=True)
