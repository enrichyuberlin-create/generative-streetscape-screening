"""Figure 8 (R1): original layout and styling kept; values from the de-duplicated PPS model.
Changes: numbers; n under each street type (reviewer request P2); 'uplift' -> 'change' in panel (b) title."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import DERIVED, INPUT, SUBMITTED, PRIVATE, TMP, HERE, OUT
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
O=str(DERIVED)+'/'
m=pd.read_csv(O+'onestep_1754_with_states_dedup.csv')
dc=pd.read_excel(O+'R1_statistics_tables_dedup.xlsx','T2b_decomp_by_cluster')
plt.rcParams.update({'font.family':'DejaVu Sans'})
EDGE='#4c78a8'; FACE='#eef3f8'; MED='#f0c84a'; DOT='#55a868'; TXT='#444444'
CLC=['#8c6d1f','#5b9a1f','#7570b3','#1a9a7a']
W,H=3093,1364; fig=plt.figure(figsize=(W/300,H/300),dpi=300)
# ---- (a)
a=fig.add_axes([182/W,1-1170/H,(1275-182)/W,(1170-88)/H])
data=[m.loc[m.Cluster==c,'delta_proxy_score'].values for c in range(4)]
bp=a.boxplot(data,positions=range(4),widths=0.58,showfliers=False,patch_artist=True,whis=1.5,
    boxprops=dict(facecolor=FACE,edgecolor=EDGE,lw=1.0),medianprops=dict(color=MED,lw=1.6),
    whiskerprops=dict(color=EDGE,lw=1.0),capprops=dict(color=EDGE,lw=1.0))
for c,d in enumerate(data):
    mu=d.mean(); a.scatter(c,mu,s=22,color=DOT,edgecolor='white',linewidth=0.5,zorder=4)
    a.text(c,mu+4.5,f'{mu:.1f}',ha='center',va='bottom',fontsize=7.6,color=TXT)
a.axhline(0,color='#444444',ls='--',lw=0.9,zorder=3)
a.set_xticks(range(4)); a.set_xticklabels([f'C{c}\nn = {len(data[c])}' for c in range(4)])
for t,c in zip(a.get_xticklabels(),CLC): t.set_color(c)
a.set_xlabel('Street type',fontsize=9.3,color=TXT); a.set_ylabel('Delta proxy score',fontsize=9.3,color=TXT)
a.set_title('(a) Delta proxy score by street type',fontsize=10.3,color=TXT,pad=7)
a.yaxis.grid(True,color='#dddddd',lw=0.5); a.set_axisbelow(True)
a.set_yticks([-50,-25,0,25,50,75,100,125]); a.set_ylim(-59,143)
# ---- (b)
F=['FD','CR','BE','HWR','SVF','GVI','RWW','TFP']
M=np.array([[dc[(dc.cluster==c)&(dc.indicator==f)].contribution.iloc[0] for f in F] for c in range(4)])
b=fig.add_axes([1550/W,1-1170/H,(2833-1550)/W,(1170-88)/H])
from matplotlib.colors import ListedColormap
cb_px=np.load(HERE/'fig8_cbar.npy')[::-1]/255.0   # colour ramp sampled from the original colour bar (bottom->top)
cmap=ListedColormap(cb_px)
im=b.imshow(M,cmap=cmap,norm=TwoSlopeNorm(0,M.min(),M.max()),aspect='auto')
for i in range(4):
    for j in range(8): b.text(j,i,f'{M[i,j]:.1f}',ha='center',va='center',fontsize=7.6,color=TXT)
for x in np.arange(-0.5,8,1): b.axvline(x,color='white',lw=1.2)
for y in np.arange(-0.5,4,1): b.axhline(y,color='white',lw=1.2)
b.set_xticks(range(8)); b.set_xticklabels(F); b.set_yticks(range(4)); b.set_yticklabels([f'C{c}' for c in range(4)])
for t,c in zip(b.get_yticklabels(),CLC): t.set_color(c)
b.set_xlabel('Indicators',fontsize=9.3,color=TXT); b.set_ylabel('Street type',fontsize=9.3,color=TXT)
b.set_title('(b) Indicator-level contribution to proxy score change',fontsize=10.3,color=TXT,pad=7)
for s in b.spines.values(): s.set_visible(False)
cax=fig.add_axes([2865/W,1-1170/H,(2918-2865)/W,(1170-88)/H])
cb=fig.colorbar(im,cax=cax); cb.outline.set_visible(False); cb.set_label('Contribution value',fontsize=9.3,color=TXT)
cb.ax.tick_params(labelsize=8.2,colors=TXT,length=3)
for ax in (a,b):
    ax.tick_params(labelsize=8.2,colors=TXT,length=3,width=0.8)
for t,c in zip(a.get_xticklabels(),CLC): t.set_color(c)
for t,c in zip(b.get_yticklabels(),CLC): t.set_color(c)
a.tick_params(axis='x',labelsize=8.0)
for s in ('top','right'): a.spines[s].set_visible(False)
for s in ('left','bottom'): a.spines[s].set_color('#444444'); a.spines[s].set_linewidth(0.8)
fig.savefig(OUT+'Figure_08.png',dpi=300,facecolor='white')
