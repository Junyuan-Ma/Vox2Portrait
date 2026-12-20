"""Assemble measured quality scores, audit findings and a pending rerun decision."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
WORK=Path('/home/mjy/work_log/baseline_evaluation_20261207')
LABELS={
    'diffusion_base5':'CMPC + U-Net 基础5轮',
    'current_arcface_52337':'CMPC + U-Net 最终微调',
    'cmu_voice2face':'CMU Voice2Face 公开权重',
    'face_from_voice_ast':'Face From Voice AST 公开权重',
    'voice2visage_random_mask':'Voice2Visage 随机训练mask（补充）',
}


def read(name):return json.loads((HERE/name).read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def main():
    measured=read('metrics.json');m=measured['metrics']
    assets=read('asset_audit.json');audio=read('audio_window_summary.json')
    native=read('native_fbank_audit.json');split=read('source_split_audit.json')
    source_filtered=read('source_filtered_sensitivity.json')
    v2v=read('voice2visage_audit.json');manifest=read('manifest_audit.json')
    # Ensure current image bytes still agree with the historical identity scoring.
    previous={}
    for directory in [WORK/'evaluation/full_shared_20261207',
        WORK/'current_comparison_20261207/base5_scoring',WORK/'current_comparison_20261207/current_scoring']:
        for r in json.loads((directory/'image_records.json').read_text()):
            previous[r['path']]=r
    verified={};detections={}
    for method in ['real_gt','diffusion_base5','current_arcface_52337','cmu_voice2face','face_from_voice_ast']:
        rows=[json.loads(line) for line in (HERE/'features'/(method+'.images.jsonl')).read_text().splitlines()]
        statuses=Counter();faces=Counter()
        for r in rows:
            old=previous[r['path']]
            assert old['image_sha256']==r['file_sha256'],r['path']
            statuses[old['status']]+=1;faces[old['face_count']]+=1
        verified[method]=len(rows)
        detections[method]=dict(total=len(rows),status_counts=dict(statuses),face_count_distribution=dict(faces))
    verification=dict(extraction=read('extraction_complete.json'),numerical=read('numerical_verification.json'),
        original_image_hashes_match_historical_identity_scoring=verified,
        all_expected_images_decoded=62478,source_manifest_rows=10413,
        all_canonical_pcm_files_valid=assets['canonical_pcm']['valid'],
        no_portrait_generation=True,no_training=True,
        source_metadata='Every scored file has its original file hash, RGB256 hash and native dimensions in features/*.images.jsonl')
    (HERE/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
    (HERE/'cached_detection_summary.json').write_text(json.dumps(detections,ensure_ascii=False,indent=2)+'\n')
    methods=list(LABELS)
    table=['| 方法 | FID↓ | KID ×1000↓（均值±子集SD） | 原生分辨率 |',
        '|---|---:|---:|---|']
    for name in methods:
        r=m[name];size=', '.join(measured['inventory_statistics'][name]['native_sizes'])
        table.append('| %s | %.3f | %.3f ± %.3f | %s |'%(LABELS[name],r['fid'],r['kid_x1000_mean'],r['kid_x1000_subset_std'],size))
    balanced=['| 方法 | 人物均衡 KID ×1000↓ |','|---|---:|']
    for name in methods:
        b=m[name]['identity_balanced']
        balanced.append('| %s | %.3f ± %.3f |'%(LABELS[name],1000*b['kid_mean'],1000*b['kid_subset_std']))
    sensitivity=['| 方法 | 原全量FID | 过滤109条后FID | 过滤后KID ×1000 |','|---|---:|---:|---:|']
    for name,r in source_filtered['metrics'].items():
        sensitivity.append('| %s | %.3f | %.3f | %.3f ± %.3f |'%(LABELS[name],m[name]['fid'],r['fid'],1000*r['kid_mean'],1000*r['kid_subset_std']))
    native_groups=[]
    for category in sorted({r['category'] for r in native['records']}):
        rs=[r for r in native['records'] if r['category']==category]
        native_groups.append('| %s | %d | %.4f | %.4f |'%(category,len(rs),
            statistics.median(r['canonical_vs_legacy_zscore_cosine'] for r in rs),
            statistics.median(r['canonical_vs_legacy_zscore_rmse'] for r in rs)))
    base=m['diffusion_base5'];fine=m['current_arcface_52337']
    text=f'''# 已有输出FID/KID与比较协议审计

完成日期：2026-12-18 UTC。任务范围：补算已有图片的FID/KID、核查比较协议；**没有训练模型、重新生成肖像、重提emotion2vec或调用付费API**。

## 1. 主要结果与论文含义

共同报告集为 **10,413对／118人**。GT及五方法共 **62,478张图片**全部读取成功；没有按人脸检出或评分筛选图片。下表中的公开权重使用不同训练数据与原生生成协议，应称“统一图像评分的迁移参考”，不能称严格同数据、同语音窗口、同采样预算的性能排行榜。

{chr(10).join(table)}

KID使用100个1,000图子集，seed=20261218；表中±为子集Monte Carlo标准差，**不是人物总体95%置信区间、训练种子误差或多次训练方差**。完整精度见[metrics.csv](metrics.csv)与[metrics.json](metrics.json)。

基础版→最终微调版：FID从 **{base['fid']:.3f}到{fine['fid']:.3f}**，下降 **{base['fid']-fine['fid']:.3f}**；KID×1000从 **{base['kid_x1000_mean']:.3f}到{fine['kid_x1000_mean']:.3f}**。这是当前报告集上的图像分布接近程度改善。结合此前R50身份R@1约1.73%→1.74%、差值区间含零的结果，可支持：

> 最终微调模型在整体图像分布指标上更接近真实测试图像，但没有可靠的目标人物身份绑定提升。

不能把FID降低解释为“真实度提高了相同比例”，也不能将该阶段差异单独归因于ArcFace损失：追加训练还改变了训练时长、学习率、batch和优化器状态。全图FID/KID亦包含构图、姿态、背景与纹理差异；CMU/AST较低的原生分辨率及规范化脸输出会影响结果，统一到256像素不等于统一生成能力。

## 2. 计算协议与验证

- 使用本地 **torch-fidelity 0.3.0**、TF转换的Inception-v3 **2048维**特征及已有冻结权重，无下载或环境升级。这是torch-fidelity指标，**不标作Clean-FID**。实现来源：[torch-fidelity](https://github.com/toshas/torch-fidelity)。
- 图像统一RGB、Pillow Lanczos至256×256，再用该实现的TF兼容双线性插值至299×299。没有对齐裁脸、抠背景、增强或JPEG重编码；GT也是同处理。
- FID使用全部10,413张的样本均值与ddof=1协方差；KID为三次多项式核的无偏MMD估计，gamma=1/2048、coef0=1。所有原始KID与×1000值均保留。
- GPU提取为FP32，关闭AMP/TF32。只加载Inception评价网络；原CMPC、U-Net、VAE和基线生成器都没有加载。特征提取约{read('extraction_complete.json')['elapsed_seconds']:.1f}秒，峰值已分配显存约{read('extraction_complete.json')['peak_allocated_mib']:.1f}MiB。
- 每组首批重复前向检查通过；FID解析平移校验与KID独立核矩阵求和校验通过。GT、本地两模型、CMU/AST共52,065张图片的新文件哈希与此前身份评分记录一致，因此可以并列讨论新画质与旧身份结果。V2V没有同一套历史文件哈希，已记录本轮指纹，但不冒称完成该项历史一致性验证。
- [features/](features/)保存逐图原文件SHA、RGB256 SHA、原始尺寸和特征；[verification.json](verification.json)保存验证。已有检测缓存的汇总在[cached_detection_summary.json](cached_detection_summary.json)，人脸检出并非自然度或结构正确性证据。

## 3. 人物均衡与共享来源的敏感性分析

主表遵循原10,413张报告集，人物样本数量不同。另固定每人8张、共944张，所有方法取相同索引，计算人物均衡KID（100个500图子集）。由于样本量变化，只比较该补充表内部，不把其绝对值与主表直接相减；小样本不另报FID。

{chr(10).join(balanced)}

主要方法的方向保持。它减轻人物样本数不均衡影响，不能替代更多独立身份和训练复现。

本轮重新计数原429,115行清单：本地dev/test人物交集确为0，但**YouTube来源视频有{len(split['shared_youtube_ids'])}个交集**，涉及dev {split['rows_in_shared_sources']['dev']}条、test {split['rows_in_shared_sources']['test']}条、{len(split['test_identities_in_shared_sources'])}个测试人物。这表明原划分不满足来源视频互斥；不等于已证明图像或语音逐字节重复。

在不查看性能选择样本的规则下，离线移除所有共享来源的109条测试配对，保留 **10,304对／118人**，复用特征重算本地两模型：

{chr(10).join(sensitivity)}

改善方向保持。此项是审计后补充敏感性分析，不是新盲测；不消除公开预训练模型的身份覆盖未知，也不能自动修复原训练/选模历史。详见[source_split_audit.json](source_split_audit.json)、[source_filtered_sensitivity.json](source_filtered_sensitivity.json)。

## 4. 音频协议审计：内容大体重叠，前端阶段不能混写

### 4.0 扩散与CMPC一阶段的历史不一致已经修复

这里必须区分两种比较。**同一系统内部：修复后扩散训练/推理与冻结CMPC一阶段的预处理已经一致，bank也已重建匹配。** 11-20的`audio_preprocessing_verification.json`记录96条真实音频与`dataloader_transformer.load_audio_feature(path,128,512)`逐元素完全相同；综合验证记录新bank含418,702行/5,994人，96张同图重编码最低余弦0.99999988，权重指纹和行序通过检查。随后基础训练重新初始化U-Net/投影器完成5轮130,840步，最终追加身份微调完成52,337步；日志都明确记录`cmpc_zscore_v1`和通过的条件兼容核验。本次FID/KID正是这两组修复后模型的输出，不是修复前输出。

**不同方法之间：**以下4.1–4.3比较的是本地修复版与CMU/AST/V2V各自的音频窗口和原生前端，不是在诊断本地系统仍存在一二阶段不一致。合理的原生前端差异本身不是错误，也不要求不同模型使用相同fbank归一化。报告应写清差异并限制“严格相同可听输入”的声明，不能将其用作旧修复失败或必须重训的证据。相关原始文件：[修复验证](/home/mjy/CMPC-main/experiments/cmpc/diffusion/pretrained/condition_fixed_20261120/verification.json)。原始绝对路径及摘要另见[audio_repair_clarification.json](audio_repair_clarification.json)。

### 4.1 CMU与AST的共同PCM已核验

两方法全部10,413行PCM SHA相同。实际逐个读取10,413个WAV，确认16kHz单声道PCM16、81,920样本，音频内容SHA与缓存记录一致；四份公开生成权重也与既有记录SHA一致。两方法仍保留原生前端：CMU有VAD及重复；AST有RMS规范化和重复至10.26秒，后者没有增加新的可听内容。

### 4.2 修复版扩散与外部基线的共同PCM处理流程不同

本地修复版扩散（与CMPC一阶段一致）：整段录音解码/去均值→Kaldi fbank→按画面时刻截512帧→不足时补零特征→逐文件z-score。外部CMU/AST评估流程：先截5.12秒波形，不足补零波形→各自原生前端。

按原代码与全量缓存解码时长推算：512个25ms窗、10ms步长的完整足迹是 **5.135秒**，不是精确5.12秒。支持区间平均IoU约 **{audio['support_iou']['mean']:.4f}**，最小约{audio['support_iou']['min']:.4f}；起点差为{audio['start_delta_ms']['min']:.1f}至{audio['start_delta_ms']['max']:.1f}毫秒，终点差为{audio['end_delta_ms']['min']:.1f}至{audio['end_delta_ms']['max']:.1f}毫秒。因此不应描述成大量语音内容完全不同，但也不能声称PCM逐字节同输入。

更应记录的是短片段：**{audio['short_fbank_count']}条**旧fbank不足512帧；共同PCM中**{audio['canonical_waveform_padded_count']}条**补了零波形。两者补齐位置不同。为核验历史来源，本轮按不看模型分数的规则，从非空时长/边界类别各抽8条，共 **{native['samples']}条**，在原torch1.7/torchaudio0.7环境重算前端：**{native['reproduced_allclose_count']}/{native['samples']}条**复现旧缓存，最大绝对误差 **{native['reproduced_max_abs_error']:.3g}**。

另测试“将补齐后的共同PCM直接送进CMPC原前端”的朴素替换，比较与原缓存z-score后的数值：

| 抽样类别 | 条数 | 标准化fbank余弦中位数 | 标准化fbank RMSE中位数 |
|---|---:|---:|---:|
{chr(10).join(native_groups)}

这里比较的是输入fbank，不是语音身份嵌入或生成性能。短片段差异较大说明**不能为追求表面同PCM，盲目改变训练时的补齐位置**。各模型保留自己的原生前端是合理的；若未来要严格统一可听内容，应先定义共同的非合成音频片段和原始有效长度，让每个模型按训练协议处理补齐，而不是直接强换缓存。此审计没有运行任何生成器，也没有证明这些输入差别改变了方法排名。逐条结果见[audio_window_audit.csv](audio_window_audit.csv)、[native_fbank_audit.json](native_fbank_audit.json)。

### 4.3 V2V补充组有更明显的时刻和额外音频条件差异

已核对V2V使用的整段WAV样本数与共同PCM缓存记载的原解码长度一致，但它的原生fbank时间定位为`frame_index // 25`再乘98。本批清单记录的fps全部为25，因此这里的主要差别是整秒量化以及98帧/秒与10ms步长对应100帧/秒的时标差异，不能解释成这批来源视频的fps不等于25。与共同窗口相比，**{v2v['absolute_start_delta_over_100ms']}条**起点相差超过100ms、**{v2v['absolute_start_delta_over_500ms']}条**超过500ms，支持区间平均IoU约 **{v2v['support_iou']['mean']:.4f}**。它还使用单独时间切片的emotion2vec音频特征，以及50步eta=1采样。

mask方面已核实：128个mask来自dev训练人物，所有实际使用供体均在该池，且与118个测试身份无交集。这排除了本轮随机mask由测试目标肖像提供的情况；不使其余音频与采样设置自动同等。该组保持**原生协议补充参考**标签。详见[voice2visage_audit.json](voice2visage_audit.json)。

## 5. 训练曝光、GT访问与历史溯源

1. **公开权重的精确训练身份覆盖仍未解决。** CMU有5个姓名/官方F–Z训练配置层面的潜在交集；这不是已证实的发布权重成员。AST作者说明使用VoxCeleb1/2中HQ对应人物，但没有本轮可核验的权重专属训练ID清单。删除5人也不能把剩余集合称为已证明干净的未见人物集。自己的VAE及其他预训练模块亦需单独标注已知/未知覆盖。见[training_exposure_audit.json](training_exposure_audit.json)。
2. **旧生成入口确实读取GT文件。** 当前源码会加载GT，并在首次批次用VAE编码取得latent形状；随后丢弃编码值，仅把形状tuple交给纯噪声采样。条件由语音与训练bank构建，源码未将GT外观特征注入条件。这是入口依赖/严格“无GT文件访问”契约问题，不能据此断言模型利用了目标外观。未来入口宜直接固定`(3,64,64)`并独立记录噪声；本轮未修改生成代码或重跑。当前源码亦不等于完整历史执行轨迹。
3. **两组旧全量生成摘要未记录seed和源码SHA。** 不能仅据脚本默认seed=0认定逐样本噪声配对。已有12-01/12-05的受控实验记录了显式噪声，可继续用于条件控制证据；全量表用于报告各既有阶段模型表现，不冒充等噪声因果消融。

本次确认的本地文件与哈希、四个权重及10,413个PCM核查结果见[asset_audit.json](asset_audit.json)。公开来源：[AST作者仓库](https://github.com/Kacper-Pietkun/Speech-to-face#used-datasets)、[CMU配置](https://github.com/cmu-mlsp/reconstructing_faces_from_voices/blob/master/config.py)。

## 6. 是否需要重跑：本轮的具体结论

| 项目 | 当前结论 | 是否需要重生成 |
|---|---|---|
| 已有图FID/KID | 完成；样本/处理/文件指纹已固定 | **不需要** |
| 原划分共享来源 | 已提供去除109条后的画质敏感性结果；若补身份敏感性，应相应重建过滤后的图库再离线评分 | **不需要生成**；更强泛化主张才考虑新来源隔离协议与训练 |
| 旧扩散与基线音频处理差别 | 当前可如实报告为迁移参考；朴素改成补零共同PCM会改变原生输入 | **本轮不重跑**；坚持严格同可听内容比较时，先定协议再选受影响方法 |
| V2V时刻、emotion与采样差异 | 保留补充组标签即可 | 只有提升为严格主基线时才需要统一输入后重推理 |
| 公开权重训练覆盖未知 | 披露并限制结论，重新生成同一批人不能消除训练曝光 | **不靠重推理解决** |
| 旧入口GT取形状、seed缺失 | 限制“无GT访问”和逐样本复现声明，未来入口明确固定latent形状/噪声 | 实现改造可另做；当前**未改、未重跑** |

**建议：现阶段可以用真实完整的画质表、身份结果、已完成条件干预和审计限制写实证论文，无需立即全量重跑。** 如决定追求更严格比较，再按[RERUN_DECISION.md](RERUN_DECISION.md)中的范围选择。缺少训练ID清单与既往测试集使用历史，不能用重新生成图片修复。

## 7. 可复现入口

```sh
# Run from /home/mjy/new_method. All products stay in this versioned directory.
/home/mjy/miniconda3/envs/arc2face_copy/bin/python -B aris_assignment/experiments/cmpc_unet_quality_20261218/prepare_audit.py
/home/mjy/miniconda3/envs/arc2face_copy/bin/python -B aris_assignment/experiments/cmpc_unet_quality_20261218/audit_source_split.py
/home/mjy/miniconda3/envs/voice2visage_new/bin/python -B aris_assignment/experiments/cmpc_unet_quality_20261218/native_fbank_audit.py
/home/mjy/miniconda3/envs/arc2face_copy/bin/python -B aris_assignment/experiments/cmpc_unet_quality_20261218/audit_assets.py
/home/mjy/miniconda3/envs/arc2face_copy/bin/python -B aris_assignment/experiments/cmpc_unet_quality_20261218/audit_voice2visage.py
# GPU feature extraction requires an available workflow lock and >=12 GiB free.
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 /home/mjy/miniconda3/envs/arc2face_copy/bin/python -u -B aris_assignment/experiments/cmpc_unet_quality_20261218/extract_quality_features.py --gpus 4 5 --batch-size 16
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 /home/mjy/miniconda3/envs/arc2face_copy/bin/python -u -B aris_assignment/experiments/cmpc_unet_quality_20261218/compute_metrics.py
/home/mjy/miniconda3/envs/arc2face_copy/bin/python -B aris_assignment/experiments/cmpc_unet_quality_20261218/build_report.py
```

Python/评价包/权重路径为本机固定环境，移动后应按记录版本配置；不把这些绝对路径当作已完成的可移植GitHub工程。代码和数据指纹见[provenance.json](provenance.json)。所有重生成与训练仍未授权。
'''
    (HERE/'QUALITY_AND_PROTOCOL_REPORT.md').write_text(text)
    decision='''# Portrait rerun decision — pending, nothing launched

User instruction: compute existing-image FID/KID and audit first; do not directly rerun outputs. Portrait reruns performed: **0**. Model training performed: **0**.

The internal CMPC-to-diffusion preprocessing and bank mismatch was already repaired, verified, and followed by fresh corrected training. Cross-method input differences below do not indicate that this internal repair failed, and do not by themselves require retraining or regeneration.

1. **Recommended current scope: keep archived outputs.** Use measured FID/KID, existing identity results, completed corrected-chain interventions and explicit transfer-comparison limitations. Existing quality results need no regeneration.
2. **Source overlap:** 109/10,413 test pairs share 36 source video IDs with local dev. Filtering existing images needs no generator; quality sensitivity is already reported on 10,304 pairs. Identity sensitivity would also need an offline gallery rebuilt from the retained GT. Strong independent-generalization claims would require a genuinely appropriate protocol, not merely a new noise seed.
3. **If strict common-audible-input comparison is selected:** first fix segment boundaries, valid waveform lengths and each model's native padding/VAD/normalization contract. One option would regenerate the two local diffusion sets (20,826 images) under a vetted common-input adapter; another would align the public baselines to native legacy supports. Neither is selected or authorized. Naively feeding synthetic padded 5.12-second PCM to the old CMPC frontend is specifically discouraged by the numeric audit. Validate a fixed small subset before any future full run.
4. **If V2V becomes a strict main baseline:** its 25fps/98-frame timing, separate emotion slice and 50-step eta=1 sampling need an explicit comparison contract. Its existing 10,413 random-mask outputs remain supplementary; no new V2V output is generated.
5. **If literal zero-GT-file-access and complete sampling provenance are required:** a future local entrypoint should use fixed latent shape (3,64,64), remove GT loading and log per-query noise identifiers. Current code inspection shows no GT appearance values entering the sampler; changing the entrypoint and regenerating are separate future actions.
6. **Training membership unknown:** rerunning public weights on the same identities will not solve this. Obtain checkpoint-specific training lists, retain transfer labels, or plan controlled retraining/new evaluation separately.

No choice above has been silently accepted on the user's behalf. Full logs, measured results and audit evidence accompany this plan.
'''
    (HERE/'RERUN_DECISION.md').write_text(decision)
    latex=['% Existing-output transfer references; see protocol caveats in report.',
        '\\begin{tabular}{lrr}', '\\toprule', 'Method & FID $\\downarrow$ & KID $\\times 10^3\\downarrow$ \\\\', '\\midrule']
    names={'diffusion_base5':'CMPC + U-Net (base)', 'current_arcface_52337':'CMPC + U-Net (fine-tuned)',
        'cmu_voice2face':'CMU Voice2Face', 'face_from_voice_ast':'Face From Voice AST',
        'voice2visage_random_mask':'Voice2Visage (supplementary)'}
    for name in methods:
        r=m[name];latex.append('%s & %.2f & $%.2f \\pm %.2f$ \\\\'%(names[name],r['fid'],r['kid_x1000_mean'],r['kid_x1000_subset_std']))
    latex+=['\\bottomrule','\\end{tabular}', '% KID +/- is subset Monte Carlo SD; not a population confidence interval.']
    (HERE/'quality_table.tex').write_text('\n'.join(latex)+'\n')
    print('REPORT_COMPLETE',len(text),'characters',flush=True)


if __name__=='__main__':
    main()
