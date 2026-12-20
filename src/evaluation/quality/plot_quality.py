"""Standalone scientific plots of the measured archived-output metrics."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent


def main():
    metrics=json.loads((HERE/'metrics.json').read_text())['metrics']
    methods=['diffusion_base5','current_arcface_52337','cmu_voice2face','face_from_voice_ast','voice2visage_random_mask']
    labels=['CMPC + U-Net: base','CMPC + U-Net: fine-tuned','CMU Voice2Face','Face From Voice AST','Voice2Visage (supp.)']
    colors=['#4778aa','#20958b','#89939e','#89939e','#bec5cd']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(10.2,3.8),sharey=True)
    positions=np.arange(len(methods))
    for axis,key,title in [(axes[0],'fid','FID (lower is better)'),(axes[1],'kid_x1000_mean',r'KID $\times 10^3$ (lower is better)')]:
        values=[metrics[k][key] for k in methods]
        bars=axis.barh(positions,values,color=colors,height=.64)
        bars[-1].set_hatch('///')
        if key=='kid_x1000_mean':
            errors=[metrics[k]['kid_x1000_subset_std'] for k in methods]
            axis.errorbar(values,positions,xerr=errors,fmt='none',ecolor='#26313a',capsize=3,lw=1)
        for y,value in zip(positions,values):
            axis.text(value+max(values)*.03,y,'%.2f'%value,va='center',fontsize=9)
        axis.set_xlim(0,max(values)*1.19);axis.set_title(title,loc='left',fontweight='bold',fontsize=11)
        axis.spines[['top','right','left']].set_visible(False)
        axis.tick_params(axis='y',length=0);axis.xaxis.grid(True,alpha=.18);axis.set_axisbelow(True)
    axes[0].set_yticks(positions,labels);axes[0].invert_yaxis()
    fig.suptitle('Existing-output evaluation: 10,413 pairs / 118 identities',y=1.0,fontsize=12,fontweight='bold')
    fig.text(.02,.015,'Uniform image scoring of transfer references; training exposure and audio contracts differ.\nKID error bars: SD across 100 subsets of 1,000 images, not population confidence intervals.',fontsize=8,color='#414b55')
    fig.tight_layout(rect=(0,.12,1,.96))
    fig.savefig(HERE/'quality_comparison.png',dpi=200,bbox_inches='tight')
    fig.savefig(HERE/'quality_comparison.pdf',bbox_inches='tight')
    plt.close(fig)
    print('PLOT_COMPLETE',flush=True)


if __name__=='__main__':
    main()
