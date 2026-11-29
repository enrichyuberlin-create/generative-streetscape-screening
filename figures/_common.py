"""Shared style and paths for the figure scripts."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
plt.rcParams.update({'font.family':'Liberation Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,
  'xtick.labelsize':8.5,'ytick.labelsize':8.5,'axes.spines.top':False,'axes.spines.right':False,
  'axes.edgecolor':'#8a8a8a','axes.linewidth':0.8,'xtick.color':'#444','ytick.color':'#444','axes.labelcolor':'#222',
  'savefig.dpi':600})
import os
_R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT=os.path.join(_R,'figures','output')+'/'; os.makedirs(OUT,exist_ok=True)
O=os.path.join(_R,'data','derived')+'/'
rng=np.random.default_rng(20261126)

GRID='#e7e7e7'; INK='#191919'; INK2='#555555'
CLC={0:'#8c6d1f',1:'#5b9a1f',2:'#6a5acd',3:'#1a9a7a'}  # as in original Figures 3/8
CLN={0:'C0 High-enclosure\nmedium-road',1:'C1 High-green\nopen',2:'C2 Traffic-facility\nintensified',3:'C3 Wide open\narterial'}
STC={'HH':'#257de0','HL':'#f47230','LH':'#00b894','LL':'#f2a600'}
STN={'HH':'High-ΔPPS / high-SFI','HL':'High-ΔPPS / low-SFI','LH':'Low-ΔPPS / high-SFI','LL':'Low-ΔPPS / low-SFI'}
PATH={'HH':'Retain for expert review (after confirmation)','HL':'Parallel search (reseeding)','LH':'Optional short iteration, early stop','LL':'Stop current generation cycle'}

# ---- additional paths used by the revision (R1) figure scripts ----
import tempfile
from pathlib import Path
HERE=Path(os.path.dirname(os.path.abspath(__file__)))
ROOT=Path(_R)
DERIVED=ROOT/'data'/'derived'
INPUT=ROOT/'data'/'input'
SUBMITTED=HERE/'submitted_panels'          # chart-only panels of the submitted figures (included)
PRIVATE=Path(os.environ.get('JAABE_PRIVATE', str(ROOT/'private_data')))  # street-view photographs, masks, ablation images (not distributed)
TMP=Path(tempfile.mkdtemp())
FONT_R='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
FONT_B='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
