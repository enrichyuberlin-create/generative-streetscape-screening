import os
import json,numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from _common import *
p=pd.read_excel(O+'control_analysis.xlsx','paired_per_image')
R=json.load(open(O+'control_summary.json'))['paired']
fig,ax=plt.subplots(1,3,figsize=(7.1,2.7))
C1,C2='#257de0','#9a9a9a'
b=np.arange(-150,260,10)
ax[0].hist(p.dPPS_ctrl,bins=b,color=C2,alpha=0.75,label='Neutral control',edgecolor='white',lw=0.4)
ax[0].hist(p.dPPS_main,bins=b,color=C1,alpha=0.6,label='Main condition',edgecolor='white',lw=0.4)
for v,c in [(R['mean_dPPS_ctrl']['est'],'#555'),(R['mean_dPPS_main']['est'],C1)]: ax[0].axvline(v,color=c,lw=1.2,ls='--')
ax[0].set_xlabel('ΔPPS'); ax[0].set_ylabel('Number of inputs'); ax[0].set_title('(a) ΔPPS',loc='left'); ax[0].legend(frameon=False,fontsize=7)
b2=np.arange(0.2,1.0,0.02)
ax[1].hist(p.SFI_ctrl,bins=b2,color=C2,alpha=0.75,edgecolor='white',lw=0.4); ax[1].hist(p.SFI_main,bins=b2,color=C1,alpha=0.6,edgecolor='white',lw=0.4)
ax[1].set_xlabel('SFI'); ax[1].set_title('(b) SFI',loc='left')
ax[2].hist(p['diff'],bins=np.arange(-80,240,8),color='#257de0',alpha=0.8,edgecolor='white',lw=0.4); ax[2].axvline(0,color='#555',lw=0.9)
ax[2].axvline(R['mean_diff']['est'],color=INK,lw=1.2,ls='--')
ax[2].text(0.97,0.95,f"mean = {R['mean_diff']['est']:.1f}\n[{R['mean_diff']['ci'][0]:.1f}, {R['mean_diff']['ci'][1]:.1f}]\n> 0 in {R['pct_main_gt_ctrl']['est']:.1f}%",transform=ax[2].transAxes,ha='right',va='top',fontsize=7)
ax[2].set_xlabel('ΔPPS main − ΔPPS control'); ax[2].set_title('(c) Paired difference',loc='left')
for a in ax: a.yaxis.grid(True,color=GRID,lw=0.6); a.set_axisbelow(True)
#fig.text(0.01,0.005,'n = 1,754 paired inputs; all images re-segmented with the same OneFormer pipeline; CI: bootstrap over sampling points.',fontsize=7,color=INK2)
fig.tight_layout(rect=(0,0.04,1,1)); fig.savefig(OUT+'Figure_S4_control.png'); plt.close()
