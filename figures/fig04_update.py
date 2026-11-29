import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import DERIVED, INPUT, SUBMITTED, PRIVATE, TMP, HERE, OUT
from PIL import Image, ImageDraw, ImageFont
import numpy as np
src=PRIVATE/'Figure_04_submitted.jpg'
im=Image.open(src).convert('RGB'); dr=ImageDraw.Draw(im)
R='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'; B='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
def patch(box,lines,font,size,ink,bg,align='left',maxw=None,lead=1.18):
    x0,y0,x1,y1=box; dr.rectangle((x0-3,y0-3,x1+3,y1+3),fill=bg)
    f=ImageFont.truetype(font,size)
    if maxw:
        while max(dr.textlength(l,font=f) for l in lines)>maxw and size>10: size-=1; f=ImageFont.truetype(font,size)
    y=y0
    for l in lines:
        w=dr.textlength(l,font=f)
        x=x0 if align=='left' else (x0+x1)/2-w/2
        dr.text((x,y),l,font=f,fill=ink); y+=size*lead
# a) LoRA training settings (two lines, regular)
patch((1586,416,2040,467),['16,000 steps; learning rate 1x10^-4;','batch size 1; L2 (MSE) loss'],R,24,(54,56,63),(255,255,255),maxw=470)
# b) fixed prompt header (bold, centred, on green)
patch((251,1658,1019,1687),['Fixed generation prompt (applied unchanged to all 1,754 inputs)'],B,30,(30,38,47),(216,234,212),align='center',maxw=800)
# d) output label
patch((2940,1248,3256,1275),['Output (generated alternative)'],B,27,(30,30,45),(255,255,255),align='center',maxw=330)
# e,f) numbered notes
patch((2291,1875,2660,1904),['Four-class semantic layout largely retained (SFI)'],B,30,(37,44,53),(255,255,255),maxw=1040)
patch((2291,1948,2850,1982),['Visible greenery share increased in this example'],B,30,(38,44,53),(255,255,255),maxw=1040)
im.save(OUT+'Figure_04.jpg',quality=95,dpi=(300,300))
