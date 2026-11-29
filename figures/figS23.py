import os
from _common import *
t=pd.read_excel(O+'R1_statistics_tables_dedup.xlsx','T9_cluster_diagnostics')
fig,ax=plt.subplots(1,2,figsize=(6.2,2.5))
ax[0].plot(t.k,t.silhouette,'-o',color='#257de0',lw=1.6,ms=4); ax[0].plot(4,t.silhouette[t.k==4],'o',ms=8,mfc='none',mec=INK)
ax[0].set_xlabel('k'); ax[0].set_ylabel('Mean silhouette coefficient'); ax[0].set_title('(a) Silhouette',loc='left')
ax[1].plot(t.k,t.inertia_WSS,'-o',color='#257de0',lw=1.6,ms=4); ax[1].set_xlabel('k'); ax[1].set_ylabel('Within-cluster sum of squares'); ax[1].set_title('(b) Elbow',loc='left')
for a in ax: a.grid(True,color=GRID,lw=0.5); a.set_axisbelow(True)
#fig.text(0.01,0.005,'k-means on five standardized semantic-share variables of 2,154 original images (10 initializations).',fontsize=7,color=INK2)
fig.tight_layout(rect=(0,0.05,1,1)); fig.savefig(OUT+'Figure_S2_cluster_diagnostics.png'); plt.close()
from PIL import Image
S=str(PRIVATE/'ablation')+'/'   # archived ablation strips (contain street-view photographs; not distributed)
ims=[Image.open(S+f) for f in ['abl_1162_180.jpg','abl_548_180.jpg']]
fig,ax=plt.subplots(2,1,figsize=(7.1,2.6))
for a,im,lab in zip(ax,ims,['1162_180','548_180']):
    W,H=im.size; im=im.crop((0,int(H*0.04),W,H)); a.imshow(im); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(False)
    a.set_ylabel(lab,fontsize=7)
heads=['Original photograph','Checkpoint + prompt\n(no LoRA, no ControlNet)','+ LoRA','+ LoRA + ControlNet','Archived one-step output']
for k,h in enumerate(heads): fig.text(0.02+0.96*(k+0.5)/5,0.985,h,ha='center',va='top',fontsize=6.8)
#fig.text(0.01,0.005,'Archived ablation outputs from the development stage; panels 2–5 are AI-generated.',fontsize=7,color=INK2)
fig.tight_layout(rect=(0,0.03,1,0.92)); fig.savefig(OUT+'Figure_S3_ablation.png',dpi=400); plt.close()
