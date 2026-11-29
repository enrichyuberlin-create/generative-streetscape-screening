# -*- coding: utf-8 -*-
"""Shared semantic-map utilities reconstructed from the authors' original scripts
(语义分割要素占比统计.py colour table; indicator formulas verified to reproduce
01_2154八指标_原始表.xlsx exactly). Input: ADE20K-palette seg maps produced by the
sd-webui-controlnet `seg_ofade20k` (OneFormer ADE20K) preprocessor."""
import numpy as np
from PIL import Image
from scipy import ndimage
_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)  # = cv2 MORPH_ELLIPSE 3x3

# BGR colour, tolerance (from the original script)
COLOR_DEFS = {
    "sky": ((230, 230, 6), 10), "tree": ((3, 200, 4), 8), "grass": ((7, 250, 5), 8), "plant": ((4, 255, 204), 10),
    "water": ((250, 230, 61), 12), "field": ((255, 9, 112), 15), "building": ((120, 120, 180), 10),
    "house": ((224, 9, 255), 12), "tower": ((184, 184, 255), 10), "ceiling": ((80, 120, 120), 10),
    "sidewalk": ((7, 255, 235), 10), "road": ((140, 140, 140), 8), "path": ((0, 31, 255), 15), "bridge": ((0, 82, 255), 12),
    "earth": ((70, 120, 120), 10), "car": ((200, 102, 0), 15), "person": ((61, 5, 150), 12), "truck": ((20, 0, 255), 15),
    "bus": ((245, 0, 255), 15), "minibike": ((255, 0, 163), 15), "railing": ((7, 62, 255), 12), "fence": ((6, 184, 255), 12),
    "wall": ((120, 120, 120), 8), "bannister": ((255, 122, 0), 12), "base": ((8, 122, 255), 12), "pole_or_column": ((255, 0, 51), 12),
    "poster": ((0, 254, 133), 15), "signboard": ((153, 5, 255), 15), "streetlight": ((255, 71, 0), 12),
    "traffic_light": ((255, 0, 41), 12), "van": ((0, 255, 163), 12),
}
MACRO = {"road": ["road", "sidewalk", "path", "bridge"], "building": ["building", "house", "tower", "wall"],
         "vegetation": ["tree", "grass", "plant", "field", "earth"], "sky": ["sky"]}
FD_CLASSES = ["sky", "tree", "grass", "plant", "water", "field", "building", "house", "tower", "ceiling", "sidewalk", "road",
              "path", "bridge", "earth", "car", "person", "truck", "bus", "minibike", "wall", "van"]
TFP_CLASSES = ["railing", "fence", "bannister", "base", "pole_or_column", "poster", "signboard", "streetlight", "traffic_light"]

def load_bgr(path, size=None):
    img = Image.open(path).convert("RGB")
    if size is not None and img.size != size:
        img = img.resize(size, Image.NEAREST)
    return np.ascontiguousarray(np.array(img)[..., ::-1])

def class_masks(bgr):
    out = {}
    for name, (c, tol) in COLOR_DEFS.items():
        lo = np.array([max(0, v - tol) for v in c], np.uint8); hi = np.array([min(255, v + tol) for v in c], np.uint8)
        m = np.all((bgr >= lo) & (bgr <= hi), axis=-1)
        out[name] = ndimage.binary_dilation(ndimage.binary_erosion(m, structure=_CROSS, border_value=1), structure=_CROSS, border_value=0)
    return out

def shares(masks):
    n = next(iter(masks.values())).size
    return {k: round(v.sum() / n, 4) for k, v in masks.items()}

def indicators(s):
    sd = lambda a, b: a / b if b > 1e-6 else 0.0
    p = np.array([s[k] for k in FD_CLASSES], float); p = p[p > 0]
    fd = 0.0 if len(p) == 0 else float(-(p / p.sum() * np.log(p / p.sum())).sum() / np.log(len(FD_CLASSES)))
    return {"FD": fd, "BE": s["building"] + s["house"],
            "HWR": sd(s["building"] + s["house"] + s["wall"] + s["tower"], s["road"] + s["sidewalk"] + s["path"] + s["bridge"] + 0.01),
            "SVF": s["sky"], "GVI": s["tree"] + s["grass"] + s["plant"] + s["field"] + s["earth"],
            "RWW": sd(s["sidewalk"], s["road"] + s["path"] + 0.01), "TFP": sum(s[k] for k in TFP_CLASSES)}

def macro_masks(masks):
    return {k: np.logical_or.reduce([masks[c] for c in v]) for k, v in MACRO.items()}

def iou(a, b):
    u = np.logical_or(a, b).sum()
    return 1.0 if u == 0 else float(np.logical_and(a, b).sum() / u)

def sfi(masks_o, masks_g):
    mo, mg = macro_masks(masks_o), macro_masks(masks_g)
    d = {f"IoU_{k}": iou(mo[k], mg[k]) for k in MACRO}
    d["SFI"] = float(np.mean(list(d.values())))
    return d

def colour_richness(path, bins=36):
    """36-bin HSV hue entropy, log10 (as in 色彩丰富度计算.py)."""
    h = np.array(Image.open(path).convert("HSV"))[..., 0].astype(float) * 360 / 255
    idx = np.minimum((h / (360 / bins)).astype(int), bins - 1)
    c = np.bincount(idx.ravel(), minlength=bins).astype(float); p = c[c > 0] / c.sum()
    return round(float(-(p * np.log10(p)).sum()), 4)
