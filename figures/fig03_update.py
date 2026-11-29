"""Figure 3 (R1): corrections on the original artwork, keeping its layout and style.
1) street-type names aligned with the text; 2) the C2 example (728_0) belonged to C0 and is replaced by the
C2 image closest to the cluster centre (459_180), with its own ADE20K map; 3) bar charts redrawn from the
clustering table in the original style, the mislabelled 'RWW' bar now labelled 'Road' (road pixel share);
SVF, GVI, BE and TFP equal the Table 1 indicators (verified)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import DERIVED, INPUT, SUBMITTED, PRIVATE, TMP, HERE, OUT
import pandas as pd, numpy as np
from PIL import Image, ImageDraw, ImageFont
import importlib.util, sys
from fig03_bars import chart
X=pd.read_excel(INPUT/'street_type_clustering_2154.xlsx')
V=['天空开敞度','绿视率','建筑围合度','道路宽广度','交通设施']
IMG={0:'321_0',1:'264_0',2:'459_180',3:'566_0'}
for k,i in IMG.items(): assert X.loc[X['图片名称']=='seg_'+i+'.jpg','Cluster'].item()==k, (k,i)
im=Image.open(PRIVATE/'Figure_03_submitted.jpg').convert('RGB'); dr=ImageDraw.Draw(im)
# 1) names
F=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf',41)
NAMES={0:'High-Enclosure Medium-Road',1:'High-Green Open',2:'Traffic-Facility Intensified',3:'Wide Open Arterial'}
CX={0:594,1:1374.5,2:2155.5,3:2933.5}   # centres of the original name lines
for (a,b),k in zip([(200,962),(972,1763),(1772,2568),(2578,3500)],range(4)):
    dr.rectangle((a,160,b,222),fill='white')
    l,t,r,bb=dr.textbbox((0,0),NAMES[k],font=F); dr.text((CX[k]-(r-l)/2-l,174-t),NAMES[k],font=F,fill=(20,20,20))
# 2) C2 photo and ADE20K map
S=str(PRIVATE/'fig3_source_images')+'/'
im.paste(Image.open(S+'459_180.jpg').convert('RGB').resize((718,538),Image.LANCZOS),(1810,387))
im.paste(Image.open(S+'seg_459_180.jpg').convert('RGB').resize((720,538),Image.NEAREST),(1810,965))
# 3) bar charts
TMP=str(TMP)+'/'
for k,(x0,y0) in {0:(200,1515),1:(997,1532),2:(1794,1532),3:(2592,1532)}.items():
    v=X.loc[X['图片名称']=='seg_'+IMG[k]+'.jpg',V].values[0].astype(float)
    chart(list(v),f'Image {k+1} Indicators',TMP+f'bar{k}.png')
    im.paste(Image.open(TMP+f'bar{k}.png').convert('RGB'),(x0,y0))
im.save(OUT+'Figure_03.png',dpi=(600,600))
