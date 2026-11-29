"""Figure 13 (R1): original layout and styling, recomputed on the corrected PPS scale (de-duplicated model).
Per state: N-run outputs (10 seeds x 40 inputs), N-run central range (10th-90th percentiles, as in the original),
K-step mean path from iter0 (original image: dPPS = 0, SFI = 1) to the iter5 mean, and the original box metrics with the
same definitions:  LH 'Peak' = mean over inputs of max_t(PPS_t - PPS_iter1), 'iter5' = mean(PPS_iter5 - PPS_iter1);
HH '% revisit HH' = share of inputs with >=1 of 10 seeds in HH, 'iter5' as above; LL '% reach HH', 'cases at iter5';
HL '% reach HH', 'Best' = mean(best seed - seed 0).  Wording: uplift/stability -> dPPS/SFI; 'Cautious iteration' ->
'Optional short iteration'; start label 'iter1' -> 'iter0' (the start point is the original image)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import DERIVED, INPUT, SUBMITTED, PRIVATE, TMP, HERE, OUT
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import gaussian_kde
import glob
import matplotlib.patheffects as pe
PE=[pe.withStroke(linewidth=2.2,foreground='white')]
for f in glob.glob('/usr/share/fonts/**/FiraSans-*.ttf',recursive=True)+glob.glob('/usr/share/fonts/**/FiraSans-*.otf',recursive=True): font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family':'Fira Sans'})
O=str(DERIVED)+'/'
N=pd.read_csv(O+'N_long_dedup.csv'); K=pd.read_csv(O+'K_long_dedup.csv')
m=pd.read_csv(O+'onestep_1754_with_states_dedup.csv'); TX=np.median(m.delta_proxy_score); TY=np.median(m.SFI)
base=K[K.iter==0].set_index('ID').P
N['x']=N.P-N.ID.map(base); K['x']=K.P-K.ID.map(base)
N['HH']=(N.x>TX)&(N.SFI>TY); K['HH']=(K.x>TX)&(K.SFI>TY)
def metrics(q):
    n=N[N.Q==q]; k=K[K.Q==q].pivot(index='ID',columns='iter',values='P'); kh=K[(K.Q==q)&(K.iter==5)]
    reach=100*n.groupby('ID').HH.any().mean(); net=(k[5]-k[1]).mean(); peak=(k[[1,2,3,4,5]].max(axis=1)-k[1]).mean()
    pv=n.pivot(index='ID',columns='seed',values='P'); best=(pv.max(axis=1)-pv[0]).mean()
    return dict(reach=reach,net=net,peak=peak,best=best,hh5=int(kh.HH.sum()))
fmt=lambda v:('+' if v>=0 else '−')+f'{abs(v):.2f}'
PAN={'LH':dict(pos=(73,118,643,493),title='Low ΔPPS / High SFI',sub='Optional short iteration',subc='#3a63b0',bg=(239,243,248),edge=(93,116,176),tc='#222222'),
     'HH':dict(pos=(735,118,1323,493),title='High ΔPPS / High SFI',sub='Retain',subc='#2f6b2f',bg=(243,246,240),edge=(78,110,69),tc='#222222'),
     'LL':dict(pos=(73,652,643,993),title='Low ΔPPS / Low SFI',sub='Stop',subc='#e0201f',bg=(243,242,242),edge=(120,120,120),tc='#222222'),
     'HL':dict(pos=(735,652,1323,993),title='High ΔPPS / Low SFI',sub='Parallel search',subc='#f07a20',bg=(253,245,241),edge=(226,122,58),tc='#a0401a')}
W,H=1346,1169; S=2
fig=plt.figure(figsize=(W*S/300,H*S/300),dpi=300)
XL=(np.floor(N.x.min()/50)*50-20, np.ceil(N.x.max()/50)*50+20); YL=(0.28,1.02)
glow=LinearSegmentedColormap.from_list('g',[(0.43,0.6,0.42,0.0),(0.43,0.6,0.42,0.35)])
out={}
for q,p in PAN.items():
    x0,y0,x1,y1=p['pos']; ax=fig.add_axes([x0/W,1-y1/H,(x1-x0)/W,(y1-y0)/H])
    ax.set_facecolor(tuple(c/255 for c in p['bg']))
    n=N[N.Q==q]; k=K[K.Q==q]
    try:
        kd=gaussian_kde(np.vstack([n.x/100,n.SFI*5])); gx,gy=np.meshgrid(np.linspace(*XL,200),np.linspace(*YL,160))
        z=kd(np.vstack([gx.ravel()/100,gy.ravel()*5])).reshape(gx.shape); ax.contourf(gx,gy,z/z.max(),levels=np.linspace(0.08,1,10),cmap=glow,zorder=1)
    except Exception as e: print(e)
    ax.scatter(n.x,n.SFI,s=9,color='#6f9a6a',alpha=0.45,edgecolor='white',linewidth=0.35,zorder=2)
    lo,hi=n.x.quantile([.1,.9]); slo,shi=n.SFI.quantile([.1,.9])
    ax.add_patch(Rectangle((lo,slo),hi-lo,shi-slo,fill=False,ls=(0,(1.2,1.6)),lw=0.9,ec='#777777',zorder=3))
    ax.axvline(TX,color='#888888',ls='--',lw=0.9,zorder=2); ax.axhline(TY,color='#888888',ls='--',lw=0.9,zorder=2)
    e5x=k[k.iter==5].x.mean(); e5y=k[k.iter==5].SFI.mean()
    ax.plot([0,e5x],[1.0,e5y],color='#f0a500',lw=1.6,zorder=5)
    ax.scatter([0,e5x],[1.0,e5y],s=34,color='#f5b51e',edgecolor='#a87400',linewidth=0.8,zorder=6)
    ax.text(-14,1.0,'iter0',fontsize=10,va='center',ha='right',color='#222222',zorder=7,path_effects=PE)
    ax.text(e5x+(16 if e5x>=0 else -16),e5y,'iter5',fontsize=10,va='center',ha='left' if e5x>=0 else 'right',color='#222222',zorder=7,path_effects=PE)
    mt=metrics(q); out[q]=mt
    L={'LH':[f"Peak {fmt(mt['peak'])}",f"iter5 {fmt(mt['net'])}"],'HH':[f"{mt['reach']:.1f}% revisit HH",f"iter5 {fmt(mt['net'])}"],
       'LL':[f"Only {mt['reach']:.1f}% reach HH",f"{mt['hh5']} cases at iter5"],'HL':[f"{mt['reach']:.1f}% reach HH",f"Best {fmt(mt['best'])}"]}[q]
    ax.text(0.87,0.86,'\n'.join(L),transform=ax.transAxes,ha='center',va='center',fontsize=10,color=p['tc'],linespacing=1.5,zorder=8,
            bbox=dict(boxstyle='round,pad=0.55,rounding_size=0.5',fc='white',alpha=0.85,ec=tuple(c/255 for c in p['edge']),lw=0.8))
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_yticks(np.arange(0.3,1.01,0.1)); ax.set_xticks([t for t in range(-200,501,100) if XL[0]<t<XL[1]])
    for s in ('top','right'): ax.spines[s].set_visible(False)
    for s in ('left','bottom'): ax.spines[s].set_color('#333333'); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(labelsize=10,colors='#222222',length=3,width=0.8)
    ax.set_xlabel('ΔPPS',fontsize=10.4,color='#222222')
    if q in ('LH','LL'): ax.set_ylabel('SFI',fontsize=10.4,color='#222222')
    cx=(x0+x1)/2/W; ty=33 if q in ('LH','HH') else 585
    fig.text(cx,1-ty/H,p['title'],ha='center',va='center',fontsize=12.6,fontweight='bold',color='#111111')
    fig.text(cx,1-(ty+40)/H,p['sub'],ha='center',va='center',fontsize=11,color=p['subc'])
fig.text(0.5,1-1094/H,'About two-thirds of reseeded outputs stay in their input\u2019s one-step state (49% for high/high inputs).',ha='center',va='center',fontsize=10.2,color='#222222')
from matplotlib.lines import Line2D
h=[Line2D([],[],marker='o',ls='none',color='#6f9a6a',alpha=0.6,ms=6),Rectangle((0,0),1,1,fill=False,ls=(0,(1.2,1.6)),ec='#777777'),
   Line2D([],[],color='#f0a500',lw=1.6,marker='o',mfc='#f5b51e',mec='#a87400',ms=5)]
fig.legend(h,['N-run outputs','N-run central range','K-step mean path'],loc='center',bbox_to_anchor=(0.5,1-1136/H),ncol=3,frameon=False,fontsize=9.8,handlelength=2.2,columnspacing=2.5)
fig.savefig(OUT+'Figure_13.png',dpi=300,facecolor='white')
print(XL, {k:{a:round(b,2) for a,b in v.items()} for k,v in out.items()})
