"""Figure 7 (R1): original artwork kept. Panel (b) is unchanged (indicator changes do not depend on the PPS model;
values verified identical). Panel (a) redrawn in the original style with the de-duplicated PPS model."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import DERIVED, INPUT, SUBMITTED, PRIVATE, TMP, HERE, OUT
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
m=pd.read_csv(DERIVED/'onestep_1754_with_states_dedup.csv')
b,a=m.proxy_score_before.values,m.proxy_score_after.values
BL,GR='#4C72B0','#55A868'
plt.rcParams.update({'font.family':'DejaVu Sans'})
W,H=1720,1409; fig=plt.figure(figsize=(W/300,H/300),dpi=300)
ax=fig.add_axes([207/W,1-1263/H,(1710-207)/W,(1263-88)/H])
# colours sampled from the original artwork: before-only, after-only, overlap
CB,CA,CO=(207/255,220/255,237/255),(212/255,234/255,211/255),(195/255,222/255,203/255)
E=np.arange(794,1216,12); hb,_=np.histogram(b,E,density=True); ha,_=np.histogram(a,E,density=True); w=np.diff(E); L=E[:-1]
kw=dict(width=w,align='edge',edgecolor='white',linewidth=0.3)
ax.bar(L,hb,color=CB,label='Before',**kw); ax.bar(L,ha,color=CA,label='After',**kw); ax.bar(L,np.minimum(hb,ha),color=CO,**kw)
mb,ma=b.mean(),a.mean()
ax.axvline(mb,color=BL,ls='--',lw=1.0); ax.axvline(ma,color=GR,ls='--',lw=1.0)
YT=ax.get_ylim()[1]
ax.text(mb,0.0110,f'{mb:.2f}',color=BL,fontsize=8.2,ha='right',va='center',bbox=dict(fc='white',ec='none',alpha=0.8,pad=0.6))
ax.text(ma,0.0100,f'{ma:.2f}',color=GR,fontsize=8.2,ha='center',va='center',bbox=dict(fc='white',ec='none',alpha=0.8,pad=0.6))
ax.set_xlim(775,1235); ax.set_ylim(0,0.0117)
ax.set_title('(a) Proxy score before and after one-step update',fontsize=10.3,color='#444444',pad=7)
ax.set_xlabel('Proxy score',fontsize=9.3,color='#444444'); ax.set_ylabel('Density',fontsize=9.3,color='#444444')
ax.tick_params(labelsize=8.2,colors='#444444',length=3,width=0.8)
for s in ('top','right'): ax.spines[s].set_visible(False)
for s in ('left','bottom'): ax.spines[s].set_color('#444444'); ax.spines[s].set_linewidth(0.8)
ax.yaxis.grid(True,color='#dddddd',lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False,fontsize=8.6,loc='upper right')
fig.savefig(str(TMP/'f7a.png'),dpi=300,facecolor='white')
O=Image.open(SUBMITTED/'Figure_07_submitted.jpg').convert('RGB')
O.paste(Image.open(str(TMP/'f7a.png')).convert('RGB'),(0,0))
O.save(OUT+'Figure_07.png',dpi=(300,300)); print(mb,ma)
