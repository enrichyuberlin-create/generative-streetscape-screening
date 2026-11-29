"""Figure 5 (R1): minimal in-place text corrections on the original artwork.
Seed1..Seed10 -> Seed 0..Seed 9 (seeds actually used: 0-9); 'Validation sample' -> 'Diagnostic subset'.
Font (Liberation Sans Bold = Arial Bold metrics), size and colour measured from the original glyphs."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import DERIVED, INPUT, SUBMITTED, PRIVATE, TMP, HERE, OUT
from PIL import Image, ImageDraw, ImageFont
import numpy as np
im=Image.open(PRIVATE/'Figure_05_submitted.jpg').convert('RGB'); A=np.array(im); dr=ImageDraw.Draw(im); f=1.7505
B='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
BAND=(79,120,150)
def centre_text(cx, top, text, size, fill):
    ft=ImageFont.truetype(B,size); l,t,r,b=dr.textbbox((0,0),text,font=ft)
    dr.text((cx-(r-l)/2-l, top-t), text, font=ft, fill=fill)
xs=[(437,577),(611,751),(785,926),(960,1101),(1134,1275)]
for row,(ya,yb) in enumerate([(445,474),(716,746)]):   # text rows of the two seed bands (original pixels)
    for i,(a,b) in enumerate(xs):
        x0,x1=int(a*f)+14,int(b*f)-14
        dr.rectangle((x0,ya,x1,yb),fill=BAND)
        centre_text((x0+x1)/2, 450 if row==0 else 722, f'Seed {i+5*row}', 27, 'white')
bg=tuple(int(v) for v in A[390,60])
dr.rectangle((110,362,480,455),fill=bg)
centre_text(296.5,372,'Diagnostic subset',40,BAND)
centre_text(296.5,414,'(n = 160)',40,BAND)
im.save(OUT+'Figure_05.png',dpi=(600,600))
