"""Figures 11 and 12 (R1): original artwork kept; only the PPS panels (a) are redrawn, in the original style, on the
corrected PPS scale (de-duplicated model, HWR/RWW transformed as in the one-step analysis). Panels (b) show SFI, which
does not depend on the PPS model, and are the original pixels (values verified identical)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import DERIVED, INPUT, SUBMITTED, PRIVATE, TMP, HERE, OUT
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
OS=os.environ.get('OPEN_SANS_TTF','/usr/share/fonts/truetype/google-fonts/ofl/opensans/OpenSans[wdth,wght].ttf')
font_manager.fontManager.addfont(OS); FAM=font_manager.FontProperties(fname=OS).get_name()
plt.rcParams.update({'font.family':FAM})
O=str(DERIVED)+'/'
N=pd.read_csv(O+'N_long_dedup.csv'); K=pd.read_csv(O+'K_long_dedup.csv')
TMP=str(TMP)+'/'
def title(fig,ax,t,ypx,H):
    cx=(ax.get_position().x0+ax.get_position().x1)/2; y=1-ypx/H
    T=fig.text(cx,y,t,fontsize=12.6,color='#222222',ha='center',va='center')
    fig.canvas.draw(); bb=T.get_window_extent().transformed(fig.transFigure.inverted())
    fig.text(bb.x0-0.004,y,'(a)',fontsize=10,color='#222222',ha='right',va='center')
def style(ax,ink='#222222'):
    for s in ('top','right'): ax.spines[s].set_visible(False)
    for s in ('left','bottom'): ax.spines[s].set_color(ink); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(labelsize=11.5,colors=ink,length=3,width=0.8)
# ---------------- Figure 11 (a)
sd=N.groupby('ID').P.std(ddof=1); med=sd.median()
W,H=900,788; fig=plt.figure(figsize=(W/150,H/150),dpi=150)
ax=fig.add_axes([95/W,1-668/H,(880-95)/W,(668-68)/H])
ax.hist(sd,bins=15,color=(195/255,208/255,193/255),edgecolor='#4e6e45',linewidth=0.7)
ax.axvline(med,color='#1f4607',ls='--',lw=1.1)
ax.text(med+0.06*sd.max(),ax.get_ylim()[1]*0.94,f'Median = {med:.2f}',color='#2f5a1f',fontsize=12,va='top')
ax.set_xlabel('SD of proxy score across 10 runs',fontsize=12,color='#222222'); ax.set_ylabel('Number of images',fontsize=12,color='#222222')
title(fig,ax,'Variability of proxy score under N-run generation',35,H)
style(ax); fig.text(55/W,1-758/H,'N = 160 images',fontsize=10.2,color='#666666',va='center')
fig.savefig(TMP+'f11a.png',dpi=150,facecolor='white'); plt.close(fig)
im=Image.open(SUBMITTED/'Figure_11_submitted.png').convert('RGB'); im.paste(Image.open(TMP+'f11a.png').convert('RGB').crop((0,0,898,788)),(0,0))
im.save(OUT+'Figure_11.png',dpi=(300,300)); print('F11 median SD',round(med,2))
# ---------------- Figure 12 (a)
W,H=1000,795; fig=plt.figure(figsize=(W/150,H/150),dpi=150)
ax=fig.add_axes([112/W,1-687/H,(987-112)/W,(687-55)/H])
data=[K[K.iter==t].P.values for t in range(6)]
FACE=(230/255,214/255,158/255); EDGE=(148/255,121/255,43/255); LINE=(112/255,86/255,6/255)
ax.boxplot(data,positions=range(6),widths=0.66,showfliers=False,patch_artist=True,whis=1.5,
  boxprops=dict(facecolor=FACE,edgecolor=EDGE,lw=0.8),medianprops=dict(color=EDGE,lw=0.9),
  whiskerprops=dict(color=EDGE,lw=0.8),capprops=dict(color=EDGE,lw=0.8))
mu=[d.mean() for d in data]; ax.plot(range(6),mu,color=LINE,lw=1.6,marker='o',ms=5,zorder=4)
ax.set_xticks(range(6)); ax.set_xticklabels([f'iter{t}' for t in range(6)])
ax.yaxis.grid(True,color='#d9d9d9',lw=0.6,ls=(0,(2,2))); ax.set_axisbelow(True)
ax.set_xlabel('Iteration',fontsize=12,color='#222222'); ax.set_ylabel('proxy score',fontsize=12,color='#222222')
title(fig,ax,'proxy score across iterative generation',25,H)
style(ax); fig.text(118/W,1-771/H,'N = 160 images',fontsize=10.2,color='#666666',va='center')
fig.savefig(TMP+'f12a.png',dpi=150,facecolor='white'); plt.close(fig)
im=Image.open(SUBMITTED/'Figure_12_submitted.png').convert('RGB'); im.paste(Image.open(TMP+'f12a.png').convert('RGB').crop((0,0,1000,795)),(0,0))
im.save(OUT+'Figure_12.png',dpi=(300,300)); print('F12 means',[round(x,1) for x in mu])
