import sys,numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
from _common import *
sys.path.insert(0,str(ROOT/'segmentation'))
src=open(ROOT/'segmentation'/'seg_validation.py',encoding='utf-8').read().split('rows = []')[0]; exec(src)
pal=np.array([(230,230,230),(128,64,128),(70,70,70),(107,142,35),(70,130,180)],np.uint8)
picks=[]
for cl in range(4):
    sub=A[(A.cluster==cl)&(A.kind=='original')]; picks.append(sub.index[0])
sub=A[A.kind!='original']; picks+= [sub.index[0]]
fig,ax=plt.subplots(len(picks),3,figsize=(7.1,1.75*len(picks)))
for r,i in enumerate(picks):
    img,kind,cl=A.image[i],A['kind'][i],A.cluster[i]
    tag='O' if kind=='original' else 'G'; name=f"{i+1:02d}_{tag}_{img}"
    gt=gt_labels(f"{U}/06_R1_REVISION/annotation/masks/{name}_mask.png"); size=gt.shape[::-1]
    p=f"{U}/论文深化/任务包3-LoRA/"+(f"测试图像语义分割/seg_{img}.jpg" if kind=='original' else f"seg_outputs/{img}.jpg")
    pr=pred_labels(p,size)
    photo=Image.open(f"{PRIVATE}/annotation_images/{name}.jpg").convert('RGB').resize(size)
    ious=[]
    for k in range(1,5):
        g,q=gt==k,pr==k; u=(g|q).sum(); ious.append((g&q).sum()/u if u else np.nan)
    for c,(im,t) in enumerate([(photo,f'{"Original" if kind=="original" else "Generated (AI)"} {img}, C{cl}'),(pal[gt],'Manual reference'),(pal[pr],'OneFormer (archived)')]):
        ax[r][c].imshow(im); ax[r][c].set_xticks([]); ax[r][c].set_yticks([]); ax[r][c].set_title(t,fontsize=7.5,loc='left')
    ax[r][2].text(1.02,0.5,'IoU\nroad %.2f\nbldg %.2f\nveg %.2f\nsky %.2f'%tuple(ious),transform=ax[r][2].transAxes,fontsize=6.5,va='center')
import matplotlib.patches as mp
fig.legend(handles=[mp.Patch(color=pal[k]/255,label=n) for k,n in [(1,'road'),(2,'building'),(3,'vegetation'),(4,'sky'),(0,'other')]],loc='lower center',ncol=5,fontsize=7,frameon=False)
fig.tight_layout(rect=(0,0.03,0.93,1)); fig.savefig('Figure_S1_segmentation_examples.png',dpi=300)
