"""Figure 6: label correction applied to the output of fig06_update.py: 'End of Current Cycle'
(stopping ends the generation loop without rejecting the street; Section 4.3).
Usage: python fig06_labels.py <Figure_06 from fig06_update.py> <out.jpg>"""
import sys
from PIL import Image, ImageDraw, ImageFont
im = Image.open(sys.argv[1]).convert('RGB'); dr = ImageDraw.Draw(im)
FB = ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf', 58)
ref = dr.textbbox((0, 0), 'Expert Review', font=FB)
dr.rectangle((2840, 1585, 3420, 1668), fill='white')
t = 'End of Current Cycle'; l, tp, r, b = dr.textbbox((0, 0), t, font=FB)
dr.text((3120 - (r - l) / 2 - l, 1603 - tp), t, font=FB, fill=(25, 25, 25))
im.save(sys.argv[2], quality=95, dpi=(300, 300))
