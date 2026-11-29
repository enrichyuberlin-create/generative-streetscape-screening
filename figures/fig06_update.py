"""Figure 6 (R1): original artwork; text-only corrections so the figure matches the revised Section 4.3.
A: 'acceptable output / Retain as final proposal' -> 'confirm with a short N-run / pass to expert review';
C: 'Cautious iteration' -> 'Optional short iteration'; bullets -> 'keep as conservative option / stop as soon as SFI falls';
'Positive Endpoint' -> 'Expert Review'; legend 'Uplift/Stability' -> 'ΔPPS/SFI'. B, D and the upper half unchanged.
Font Liberation Serif (Times metrics); sizes and colours measured from the original glyphs."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import DERIVED, INPUT, SUBMITTED, PRIVATE, TMP, HERE, OUT
from PIL import Image, ImageDraw, ImageFont
im=Image.open(SUBMITTED/'Figure_06_submitted.jpg').convert('RGB'); dr=ImageDraw.Draw(im)
R='/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf'; B='/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf'
FR=ImageFont.truetype(R,47); FB=ImageFont.truetype(B,58); FL=ImageFont.truetype(R,47); FLB=ImageFont.truetype(B,47)
INK=(25,25,25)
top_ref=dr.textbbox((0,0),'acceptable output',font=FR)[1]
def left(x,top,t,f=FR): dr.text((x,top-top_ref),t,font=f,fill=INK)
def centre(cx,top,t,f):
    l,tp,r,b=dr.textbbox((0,0),t,font=f); dr.text((cx-(r-l)/2-l,top-tp),t,font=f,fill=INK)
FA=(220,233,213); FC=(219,233,246)
# box A bullets
dr.rectangle((168,1292,870,1425),fill=FA)
left(178,1304,'confirm with a short N-run'); left(178,1371,'pass to expert review')
# box C title and bullets
dr.rectangle((1860,1160,2600,1228),fill=FC)
centre(2225,1174,'Optional short iteration',FB)
dr.rectangle((1912,1292,2600,1425),fill=FC)
left(1923,1304,'keep as conservative option'); left(1923,1371,'stop as soon as SFI falls')
# endpoint label
dr.rectangle((255,1590,745,1668),fill='white'); centre(496,1603,'Expert Review',FB)
# legend line
dr.rectangle((500,1738,3100,1818),fill='white')
parts=[('HH:',(108,154,79)),(' High ΔPPS, High SFI | ',INK),('HL:',(234,114,40)),(' High ΔPPS, Low SFI | ',INK),
       ('LH:',(47,127,182)),(' Low ΔPPS, High SFI | ',INK),('LL:',(188,63,81)),(' Low ΔPPS, Low SFI',INK)]
fonts=[FLB if p[0].endswith(':') else FL for p in parts]
W=sum(dr.textlength(p[0],font=f) for p,f in zip(parts,fonts)); x=1788-W/2
ref=dr.textbbox((0,0),'High',font=FL)[1]
for (t,c),f in zip(parts,fonts):
    dr.text((x,1758-ref),t,font=f,fill=c); x+=dr.textlength(t,font=f)
im.save(OUT+'Figure_06.png',dpi=(300,300))
