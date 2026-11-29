"""Figure 4: label corrections applied to the output of fig04_update.py.
- panel 2 header: 'Training-loss screenshots (logs not retained)'
- panel 1 header: 'Example streets by Bradley-Terry score level'
- panel 1 instruction text: spacing and two typos corrected.
Usage: python fig04_labels.py <Figure_04 from fig04_update.py> <out.jpg>"""
import sys
from PIL import Image, ImageDraw, ImageFont
src, out = sys.argv[1], sys.argv[2]
im = Image.open(src).convert('RGB'); dr = ImageDraw.Draw(im)
R = '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
B = '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'


def centred(box, text, font, size, ink, bg):
    x0, y0, x1, y1 = box
    dr.rectangle(box, fill=bg)
    f = ImageFont.truetype(font, size)
    l, t, r, b = dr.textbbox((0, 0), text, font=f)
    cx = (x0 + x1) / 2
    dr.text((cx - (r - l) / 2 - l, (y0 + y1) / 2 - (b - t) / 2 - t), text, font=f, fill=ink)


centred((1300, 556, 2075, 597), 'Training-loss screenshots (logs not retained)', B, 29, (20, 20, 20), (214, 231, 241))
centred((200, 742, 1074, 782), 'Example streets by Bradley–Terry score level', B, 30, (20, 20, 20), (216, 234, 212))
# instruction text (three lines, regular)
dr.rectangle((74, 200, 800, 283), fill=(255, 255, 255))
f = ImageFont.truetype(R, 24)
lines = ['Choose the street scene that makes you feel more relaxed,',
         'pleasant, and willing to stay for a while. Focus on visual',
         'comfort, walkability, greenery, and human-scale environment.']
for i, l in enumerate(lines):
    dr.text((79, 204 + 25 * i), l, font=f, fill=(15, 15, 15))
im.save(out, quality=95, dpi=(300, 300))
