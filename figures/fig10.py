"""Figure 10 (R1): original styling; values from the de-duplicated PPS model (thresholds 20.48 / 0.603).
Wording: 'uplift / stability' -> 'ΔPPS / SFI' (as in Figure 6). Quadrant colours sampled from the original."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import DERIVED, INPUT, SUBMITTED, PRIVATE, TMP, HERE, OUT
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
m=pd.read_csv(DERIVED/'onestep_1754_with_states_dedup.csv')
x=m.delta_proxy_score.values; y=m.SFI.values; tx=np.median(x); ty=np.median(y)
n={'LH':((x<=tx)&(y>ty)).sum(),'HH':((x>tx)&(y>ty)).sum(),'LL':((x<=tx)&(y<=ty)).sum(),'HL':((x>tx)&(y<=ty)).sum()}
print(tx,ty,n)
plt.rcParams.update({'font.family':'DejaVu Sans'}); TXT='#444444'
W,H=2245,1649; fig=plt.figure(figsize=(W/300,H/300),dpi=300)
ax=fig.add_axes([165/W,1-1502/H,(2215-165)/W,(1502-85)/H])
XL=(-90,306); YL=(0.158,0.928)
c=lambda r,g,b:(r/255,g/255,b/255)
ax.fill_between([XL[0],tx],ty,YL[1],color=c(238,243,249),zorder=0,lw=0)
ax.fill_between([tx,XL[1]],ty,YL[1],color=c(237,247,236),zorder=0,lw=0)
ax.fill_between([XL[0],tx],YL[0],ty,color=c(242,242,242),zorder=0,lw=0)
ax.fill_between([tx,XL[1]],YL[0],ty,color=c(249,238,232),zorder=0,lw=0)
ax.scatter(x,y,marker='x',s=24,lw=0.75,color='#4C72B0',alpha=0.35,zorder=3)
ax.axvline(tx,color='#444444',ls='--',lw=0.9,zorder=4); ax.axhline(ty,color='#444444',ls='--',lw=0.9,zorder=4)
ax.text(tx+2,0.917,f'ΔPPS = {tx:.2f}',fontsize=8.0,color=TXT,va='center')
ax.text(XL[0]+4,ty+0.006,f'SFI = {ty:.3f}',fontsize=8.0,color=TXT,va='bottom')
kw=dict(fontsize=8.5,color=TXT,va='top',linespacing=1.05)
ax.text(XL[0]+12,0.898,f'Low ΔPPS / High SFI\n(n = {n["LH"]})',**kw)
ax.text(tx+14,0.898,f'High ΔPPS / High SFI\n(n = {n["HH"]})',**kw)
ax.text(XL[0]+12,0.236,f'Low ΔPPS / Low SFI\n(n = {n["LL"]})',**kw)
ax.text(tx+14,0.236,f'High ΔPPS / Low SFI\n(n = {n["HL"]})',**kw)
ax.set_xlim(*XL); ax.set_ylim(*YL)
ax.set_xticks([-50,0,50,100,150,200,250,300]); ax.set_yticks(np.arange(0.2,0.95,0.1))
ax.grid(True,color='#e3e3e3',lw=0.5,zorder=1)
ax.set_title('Joint classification in the ΔPPS–SFI space',fontsize=10.2,color=TXT,pad=7)
ax.set_xlabel('ΔPPS',fontsize=9.3,color=TXT); ax.set_ylabel('SFI',fontsize=9.3,color=TXT)
ax.tick_params(labelsize=8.2,colors=TXT,length=3,width=0.8)
for s in ('top','right'): ax.spines[s].set_visible(False)
for s in ('left','bottom'): ax.spines[s].set_color('#444444'); ax.spines[s].set_linewidth(0.8)
fig.savefig(OUT+'Figure_10.png',dpi=300,facecolor='white')
