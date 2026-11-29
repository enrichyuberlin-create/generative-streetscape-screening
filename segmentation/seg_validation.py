"""Validation of OneFormer-ADE20K masks against manual 4-class reference masks (40 Haining images)."""
import sys, json, numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'segmentation'))
from seg_metrics import load_bgr, class_masks, macro_masks
# U: local folder holding the reference masks and the archived/re-segmented OneFormer maps (not distributed)
U = os.environ.get('JAABE_ROOT', str(ROOT / 'private_data'))
A = pd.read_csv(ROOT / 'data' / 'input' / 'annotation_list.csv')
PAL = {1: (128, 64, 128), 2: (70, 70, 70), 3: (107, 142, 35), 4: (70, 130, 180)}
NAMES = {1: 'road', 2: 'building', 3: 'vegetation', 4: 'sky'}
rng = np.random.default_rng(5)

def gt_labels(p):
    a = np.array(Image.open(p).convert('RGB')); lab = np.zeros(a.shape[:2], np.uint8)
    for k, c in PAL.items(): lab[np.all(a == c, -1)] = k
    return lab

def pred_labels(seg_path, size):
    mm = macro_masks(class_masks(load_bgr(seg_path)))
    lab = np.zeros(next(iter(mm.values())).shape, np.uint8)
    for k, n in NAMES.items(): lab[mm[n]] = k
    return np.array(Image.fromarray(lab).resize(size, Image.NEAREST))

def boundary_ignore(gt, r):
    if r == 0: return np.ones_like(gt, bool)
    edge = np.zeros_like(gt, bool)
    edge[:, 1:] |= gt[:, 1:] != gt[:, :-1]; edge[1:, :] |= gt[1:, :] != gt[:-1, :]
    return ~ndimage.binary_dilation(edge, iterations=r)

rows = []
for i, (img, kind, cl) in enumerate(zip(A.image, A['kind'], A.cluster)):
    tag = 'O' if kind == 'original' else 'G'; name = f"{i+1:02d}_{tag}_{img}"
    gt = gt_labels(f"{U}/06_R1_REVISION/annotation/masks/{name}_mask.png"); size = gt.shape[::-1]
    sources = {'archived': f"{U}/论文深化/任务包3-LoRA/" + (f"测试图像语义分割/seg_{img}.jpg" if kind == 'original' else f"seg_outputs/{img}.jpg"),
               'resegmented': f"{U}/06_R1_REVISION/control_run/" + ("SEG_original/" if kind == 'original' else "SEG_main/") + f"{img}.png"}
    for src, p in sources.items():
        pr = pred_labels(p, size)
        for r in (0, 3):
            keep = boundary_ignore(gt, r)
            d = dict(image=img, kind=kind, cluster=int(cl), source=src, band=r, n_eval=int(keep.sum()),
                     acc5=float((gt[keep] == pr[keep]).mean()))
            for k, n in NAMES.items():
                g, q = (gt == k) & keep, (pr == k) & keep
                d[f'I_{n}'] = int((g & q).sum()); d[f'U_{n}'] = int((g | q).sum())
                d[f'gt_share_{n}'] = float((gt == k).mean()); d[f'pred_share_{n}'] = float((pr == k).mean())
            rows.append(d)
D = pd.DataFrame(rows)

def pooled(df):
    out = {n: df[f'I_{n}'].sum() / df[f'U_{n}'].sum() for n in NAMES.values()}
    out['mIoU'] = float(np.mean(list(out.values()))); out['pixel_acc_5class'] = float((df.acc5 * df.n_eval).sum() / df.n_eval.sum())
    return out

res = []
for src in ['archived', 'resegmented']:
    for band in (0, 3):
        for subset, sel in [('all 40', None), ('original 32', 'original'), ('generated 8', 'generated_main')]:
            df = D[(D.source == src) & (D.band == band)]
            if sel: df = df[df.kind == sel]
            est = pooled(df); ids = df.image.values; bs = []
            for _ in range(2000):
                s = df.iloc[rng.integers(0, len(df), len(df))]; bs.append(pooled(s))
            row = dict(masks=src, boundary_band_px=band, subset=subset, n_images=len(df))
            for k, v in est.items():
                row[k] = v; row[k + '_CI'] = '[%.3f, %.3f]' % tuple(np.percentile([b[k] for b in bs], [2.5, 97.5]))
            res.append(row)
R = pd.DataFrame(res)
# by street type (archived, band 3, originals)
bt = []
for cl, df in D[(D.source == 'archived') & (D.band == 3) & (D.kind == 'original')].groupby('cluster'):
    bt.append(dict(cluster=cl, n=len(df), **pooled(df)))
BT = pd.DataFrame(bt)
# share agreement (share-type indicators): model vs reference shares, archived, no band
S = D[(D.source == 'archived') & (D.band == 0)]
sh = []
for n in NAMES.values():
    g, p = S[f'gt_share_{n}'], S[f'pred_share_{n}']
    sh.append(dict(element=n, reference_mean=g.mean(), model_mean=p.mean(), mean_bias=(p - g).mean(), MAE=(p - g).abs().mean(),
                   pearson_r=np.corrcoef(g, p)[0, 1], spearman=pd.Series(g).corr(pd.Series(p), method='spearman')))
SH = pd.DataFrame(sh)
# reproducibility of archived vs re-segmented masks
RP = []
for img, kind in zip(A.image, A['kind']):
    tag = 'O' if kind == 'original' else 'G'
    gtsize = (1024, 768)
    a = pred_labels(f"{U}/论文深化/任务包3-LoRA/" + (f"测试图像语义分割/seg_{img}.jpg" if kind == 'original' else f"seg_outputs/{img}.jpg"), gtsize)
    b = pred_labels(f"{U}/06_R1_REVISION/control_run/" + ("SEG_original/" if kind == 'original' else "SEG_main/") + f"{img}.png", gtsize)
    RP.append({n: ((a == k) & (b == k)).sum() / max(((a == k) | (b == k)).sum(), 1) for k, n in NAMES.items()} | {'agree': (a == b).mean()})
RP = pd.DataFrame(RP).mean()
with pd.ExcelWriter(ROOT / 'data' / 'derived' / 'segmentation_validation.xlsx') as w:
    R.to_excel(w, 'pooled_IoU', index=False); BT.to_excel(w, 'by_street_type', index=False); SH.to_excel(w, 'share_agreement', index=False)
    D.to_excel(w, 'per_image', index=False); RP.to_frame('mean').to_excel(w, 'archived_vs_resegmented')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(R[['masks', 'boundary_band_px', 'subset', 'n_images', 'road', 'building', 'vegetation', 'sky', 'mIoU', 'mIoU_CI', 'pixel_acc_5class']].round(3).to_string())
print(R[['masks','boundary_band_px','subset','road_CI','building_CI','vegetation_CI','sky_CI']].to_string())
print(BT.round(3).to_string()); print(SH.round(3).to_string()); print(RP.round(3).to_string())
