import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
COL=['#4e79a7','#f28e2b','#e15759','#76b7b2','#59a14f']
def chart(vals, title, path, labels=('SVF','GVI','BE','Road','TFP'), W=735, H=645):
    plt.rcParams.update({'font.family':'DejaVu Sans'})
    fig=plt.figure(figsize=(W/100,H/100),dpi=100)
    ax=fig.add_axes([83/W, 1-521/H, (710-83)/W, (521-55)/H])
    ax.bar(range(5),vals,width=0.8,color=COL,zorder=3)
    for i,v in enumerate(vals): ax.text(i,v+0.008,f'{v:.2f}',ha='center',va='bottom',fontsize=16,color='#333333',zorder=4)
    ax.set_ylim(0,0.6); ax.set_yticks([0,0.1,0.2,0.3,0.4,0.5,0.6]); ax.set_yticklabels([f'{t:.1f}' for t in [0,0.1,0.2,0.3,0.4,0.5,0.6]],fontsize=26)
    ax.set_xlim(-0.6,4.6); ax.set_xticks(range(5)); ax.set_xticklabels(labels,rotation=45,fontsize=26,ha='center',va='top')
    ax.grid(True,ls='--',lw=0.9,color='#bdbdbd',zorder=0)
    for s in ('top','right'): ax.spines[s].set_visible(False)
    for s in ('left','bottom'): ax.spines[s].set_linewidth(2.4); ax.spines[s].set_color('#222222')
    ax.tick_params(axis='both',length=0,pad=5,colors='#222222')
    ax.set_title(title,fontsize=19,color='#444444',pad=12)
    fig.savefig(path,dpi=100,facecolor='white'); plt.close(fig)
if __name__=='__main__':
    from _common import TMP
    chart([0.19,0.14,0.28,0.17,0.00],'Image 1 Indicators',str(TMP/'rep0.png'),labels=('SVF','GVI','BE','RWW','TFP'))
