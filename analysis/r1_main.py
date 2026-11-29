# -*- coding: utf-8 -*-
"""
JAABE R1 revision - statistical re-analysis from the original result tables.
All inputs are read-only copies of the authors' original result tables (survey judgments,
indicator tables, clustering and repeated-generation tables) in data/input. Nothing is simulated.
"""
import os as _os
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
IN = _os.path.join(REPO, "data", "input")
import json, os, sys, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score, cohen_kappa_score
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
warnings.filterwarnings("ignore")



SURVEY = f"{IN}/survey_judgments_all_returned_sheets.xlsx"
OUT = sys.argv[1] if len(sys.argv) > 1 else _os.path.join(REPO, "data", "derived")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261126)
B = 5000

F = ['FD', 'CR', 'BE', 'HWR', 'SVF', 'GVI', 'RWW', 'TFP']
COEF = dict(FD=-51.7979115336, CR=-27.7036399087, BE=229.8281041945, HWR=-196.8652575826,
            SVF=19.8373837070, GVI=314.4821873714, RWW=-11.9561001142, TFP=-479.1890489676)
INTERCEPT = 1048.5666887939
HWR_P99, RWW_P99 = 2.230711, 29.321181
CLNAME = {0: 'High-enclosure medium-road', 1: 'High-green open', 2: 'Traffic-facility intensified', 3: 'Wide open arterial'}
QMAP = {'高高': 'HH', '高低': 'HL', '低高': 'LH', '低低': 'LL'}

MODEL = os.environ.get("MODEL", "dedup")   # 'dedup' (main analysis) or 'original' (published model, sensitivity)
COEF_ORIG = dict(COEF); INTERCEPT_ORIG = INTERCEPT
_sv = pd.read_excel(SURVEY)
_pl = pd.read_csv(f"{IN}/pair_list_shuffled.csv"); _pl.columns = ['imageA', 'imageB']
_pos = dict(zip(_pl.imageA + '|' + _pl.imageB, _pl.index // 200 + 1))
_sv['k'] = _sv.imageA + '|' + _sv.imageB; _sv['task'] = _sv.k.map(_pos)
_sv['sheet'] = _sv['来源文件']; _m5 = _sv['来源文件'] == '1-5.csv'; _sv.loc[_m5, 'sheet'] = '1-5.csv#' + (np.arange(_m5.sum()) // 200).astype(str)
_groups = {}
for s_ in _sv.sheet.unique():
    sig = tuple(_sv[_sv.sheet == s_].sort_values('k')[['k', 'winner']].itertuples(index=False, name=None)); _groups.setdefault(sig, []).append(s_)
DUP_GROUPS = [sorted(v) for v in _groups.values() if len(v) > 1]
KEEP = set(min(v) for v in _groups.values())
SV_ALL = _sv; SV_DEDUP = _sv[_sv.sheet.isin(KEEP)].copy()
IMGS = sorted(set(_sv.imageA) | set(_sv.imageB)); IX = {k: i for i, k in enumerate(IMGS)}

def bt_fit(x, iters=3000):
    A = x.imageA.map(IX).values; Bb = x.imageB.map(IX).values; W = np.where(x.winner == x.imageA, A, Bb); L = np.where(x.winner == x.imageA, Bb, A)
    n = len(IMGS); w = np.bincount(W, minlength=n).astype(float); p = np.ones(n)
    for _ in range(iters):
        den = np.zeros(n); s_ = 1 / (p[W] + p[L]); np.add.at(den, W, s_); np.add.at(den, L, s_)
        pn = (w + 1e-9) / den; pn /= np.exp(np.mean(np.log(pn)))
        if np.max(np.abs(pn - p)) < 1e-11: p = pn; break
        p = pn
    return np.log(p)

MOD400 = pd.read_excel(f"{IN}/12_400image_modeling_table_en.xlsx")
SCALE_SD = 117.5715  # SD of the 1000-centred display scale used in the original submission
if MODEL == 'dedup':
    th = bt_fit(SV_DEDUP); th = (th - th.mean()) / th.std(ddof=1)
    MOD400['target'] = MOD400.image.map(dict(zip(IMGS, 1000 + SCALE_SD * th)))
else:
    MOD400['target'] = MOD400.bt_score_mapped_to_elo
_tr = pd.read_csv(f"{IN}/grouped_80_20/train_image_ids.csv").iloc[:, 0]
_A = MOD400[MOD400.image.isin(_tr)]
_lr = LinearRegression().fit(_A[F], _A.target)
COEF = dict(zip(F, _lr.coef_)); INTERCEPT = float(_lr.intercept_)

def pps(d, transform):
    d = d.copy()
    if transform:
        d['HWR'] = np.log1p(d['HWR'].clip(0, HWR_P99)); d['RWW'] = np.log1p(d['RWW'].clip(0, RWW_P99))
    return INTERCEPT + sum(c * d[k] for k, c in COEF.items())

def ci(a):
    return np.percentile(a, [2.5, 97.5])

R = {}            # json summary
sheets = {}       # excel output

# ---------------------------------------------------------------- 1754 one-step table
m = pd.read_excel(f"{IN}/1754_final_merged_score_table.xlsx")
m['point'] = m.image.str.split('_').str[0]
m['PPS_before_published'] = m.proxy_score_before; m['dPPS_published'] = m.delta_proxy_score
m['proxy_score_before'] = INTERCEPT + sum(COEF[f] * m[f + '_before'] for f in F)
m['proxy_score_after'] = INTERCEPT + sum(COEF[f] * m[f + '_after'] for f in F)
m['delta_proxy_score'] = m.proxy_score_after - m.proxy_score_before
m['d'] = m.delta_proxy_score
pts = m.point.unique(); idx_by_pt = {p: np.where(m.point.values == p)[0] for p in pts}
R['n_images'] = len(m); R['n_points_1754'] = len(pts)
R['images_per_point_1754'] = m.groupby('point').size().value_counts().to_dict()

def cluster_boot(fun, B=B):
    """bootstrap resampling sampling points (both directions kept together)."""
    out = []
    for _ in range(B):
        sel = rng.choice(pts, len(pts), replace=True)
        ii = np.concatenate([idx_by_pt[p] for p in sel])
        out.append(fun(m.iloc[ii]))
    return np.array(out)

med_d, med_s = m.d.median(), m.SFI.median()
R['thresholds'] = dict(median_dPPS=med_d, median_SFI=med_s)

# --- 1. headline statistics with point-cluster bootstrap CIs
def head(x):
    return [x.proxy_score_before.mean(), x.proxy_score_after.mean(), x.d.mean(), x.d.median(), (x.d > 0).mean() * 100,
            stats.pearsonr(x.d, x.SFI)[0], stats.spearmanr(x.d, x.SFI)[0], x.SFI.median(), x.SFI.mean()]
names = ['PPS_before_mean', 'PPS_after_mean', 'dPPS_mean', 'dPPS_median', 'positive_pct', 'pearson_dPPS_SFI',
         'spearman_dPPS_SFI', 'SFI_median', 'SFI_mean']
est = head(m); bs = cluster_boot(head)
# image-level (naive) bootstrap for comparison
bsi = np.array([head(m.iloc[rng.integers(0, len(m), len(m))]) for _ in range(2000)])
t1 = pd.DataFrame({'statistic': names, 'estimate': est,
                   'CI95_low_point_bootstrap': np.percentile(bs, 2.5, 0), 'CI95_high_point_bootstrap': np.percentile(bs, 97.5, 0),
                   'CI95_low_image_bootstrap': np.percentile(bsi, 2.5, 0), 'CI95_high_image_bootstrap': np.percentile(bsi, 97.5, 0)})
# Wilson interval for positive rate (image-level reference)
k = (m.d > 0).sum(); n = len(m); z = 1.959964
p_ = k / n; den = 1 + z**2 / n; cen = (p_ + z**2 / (2 * n)) / den; hw = z * np.sqrt(p_ * (1 - p_) / n + z**2 / (4 * n * n)) / den
R['positive_wilson'] = [100 * (cen - hw), 100 * (cen + hw)]
# paired t-test and Wilcoxon (image-level, descriptive)
R['paired_t'] = list(stats.ttest_1samp(m.d, 0)); R['wilcoxon_p'] = float(stats.wilcoxon(m.d).pvalue)
R['rounding'] = dict(before=m.proxy_score_before.mean(), after=m.proxy_score_after.mean(),
                     diff_of_means=m.proxy_score_after.mean() - m.proxy_score_before.mean(), mean_of_diffs=m.d.mean(),
                     diff_of_rounded=round(m.proxy_score_after.mean(), 2) - round(m.proxy_score_before.mean(), 2))
sheets['T1_headline_CI'] = t1

# --- 2. full eight-indicator decomposition (with point bootstrap CI of contributions)
def decomp(x):
    return [COEF[f] * (x[f + '_after'] - x[f + '_before']).mean() for f in F]
dec = decomp(m); bsd = cluster_boot(decomp, 2000)
t2 = pd.DataFrame({'indicator': F,
                   'mean_before': [m[f + '_before'].mean() for f in F], 'mean_after': [m[f + '_after'].mean() for f in F],
                   'mean_change': [(m[f + '_after'] - m[f + '_before']).mean() for f in F],
                   'coefficient': [COEF[f] for f in F], 'contribution': dec,
                   'contrib_CI_low': np.percentile(bsd, 2.5, 0), 'contrib_CI_high': np.percentile(bsd, 97.5, 0),
                   'share_of_dPPS_pct': np.array(dec) / m.d.mean() * 100})
t2.loc[len(t2)] = ['Sum', np.nan, np.nan, np.nan, np.nan, sum(dec), np.nan, np.nan, 100.0]
sheets['T2_decomposition'] = t2
R['decomp_sum'] = sum(dec)

# decomposition by cluster
rows = []
for c, g in m.groupby('Cluster'):
    for f in F:
        rows.append([c, CLNAME[c], len(g), f, (g[f + '_after'] - g[f + '_before']).mean(), COEF[f] * (g[f + '_after'] - g[f + '_before']).mean()])
sheets['T2b_decomp_by_cluster'] = pd.DataFrame(rows, columns=['cluster', 'name', 'n', 'indicator', 'mean_change', 'contribution'])

# --- 3. cluster summaries with CIs
rows = []
for c, g in m.groupby('Cluster'):
    gp = g.point.unique(); gi = {p: np.where(g.point.values == p)[0] for p in gp}
    bb = []
    for _ in range(3000):
        sel = rng.choice(gp, len(gp), replace=True); ii = np.concatenate([gi[p] for p in sel]); x = g.iloc[ii]
        bb.append([x.d.mean(), (x.d > 0).mean() * 100, x.SFI.mean()])
    bb = np.array(bb)
    rows.append([c, CLNAME[c], len(g), len(gp), g.d.mean(), *ci(bb[:, 0]), g.d.median(), (g.d > 0).mean() * 100, *ci(bb[:, 1]),
                 g.SFI.mean(), *ci(bb[:, 2]), g.SFI.median(), stats.spearmanr(g.d, g.SFI)[0]])
t3 = pd.DataFrame(rows, columns=['cluster', 'name', 'n_images', 'n_points', 'dPPS_mean', 'dPPS_CI_low', 'dPPS_CI_high', 'dPPS_median',
                                 'positive_pct', 'pos_CI_low', 'pos_CI_high', 'SFI_mean', 'SFI_CI_low', 'SFI_CI_high', 'SFI_median', 'spearman_dPPS_SFI'])
sheets['T3_cluster_summary'] = t3
R['kruskal_dPPS_by_cluster'] = list(stats.kruskal(*[g.d for _, g in m.groupby('Cluster')]))
R['kruskal_SFI_by_cluster'] = list(stats.kruskal(*[g.SFI for _, g in m.groupby('Cluster')]))

# cluster n in each data partition
sc = pd.read_excel(f"{IN}/sfi_culster.xlsx", sheet_name=0)
mod400 = pd.read_excel(f"{IN}/12_400image_modeling_table_en.xlsx")
sc['img'] = sc.base_name.astype(str) + '.jpg'
in400 = sc.img.isin(mod400.image)
sl160 = pd.read_excel(f"{IN}/final_160_sampling_list.xlsx", sheet_name=0)
part = pd.DataFrame({'all_2154': sc.Cluster.value_counts().sort_index(),
                     'calibration_400': sc[in400].Cluster.value_counts().sort_index(),
                     'generation_1754': m.Cluster.value_counts().sort_index()})
part['diagnostic_160'] = sl160.Street_type.str[1].astype(int).value_counts().sort_index() if sl160.Street_type.str[0].eq('C').all() else np.nan
part.index = [f"{i} {CLNAME[i]}" for i in part.index]
sheets['T3b_cluster_n_by_partition'] = part.reset_index()

# --- 4. threshold sensitivity, boundary samples, bootstrap state stability
def states(d, s, td, ts):
    hd, hs = d >= td, s >= ts
    return np.where(hd & hs, 'HH', np.where(hd & ~hs, 'HL', np.where(~hd & hs, 'LH', 'LL')))
base_state = states(m.d.values, m.SFI.values, med_d, med_s)
m['state'] = base_state
schemes = {
    'median/median (main)': (med_d, med_s),
    'dPPS>0 / SFI median': (0.0, med_s),
    'mean/mean': (m.d.mean(), m.SFI.mean()),
    'P40/P60': (m.d.quantile(.4), m.SFI.quantile(.6)),
    'P60/P40': (m.d.quantile(.6), m.SFI.quantile(.4)),
    'tertile-high/tertile-high': (m.d.quantile(2 / 3), m.SFI.quantile(2 / 3)),
    'median / SFI 0.55': (med_d, 0.55),
    'median / SFI 0.65': (med_d, 0.65),
    'dPPS 40 (approx. half MAE) / median': (40.0, med_s),
}
rows = []
for nm, (td, ts) in schemes.items():
    s = states(m.d.values, m.SFI.values, td, ts)
    vc = pd.Series(s).value_counts()
    rows.append([nm, td, ts] + [int(vc.get(k, 0)) for k in ['HH', 'HL', 'LH', 'LL']] +
                [(s == base_state).mean() * 100, cohen_kappa_score(base_state, s)])
sheets['T4_threshold_sensitivity'] = pd.DataFrame(rows, columns=['scheme', 'dPPS_threshold', 'SFI_threshold', 'HH', 'HL', 'LH', 'LL',
                                                                 'same_state_as_main_pct', 'kappa_vs_main'])
# boundary bands
bands = []
for wd, ws in [(5, .025), (10, .05), (14.80, .036)]:
    near = (np.abs(m.d - med_d) < wd) | (np.abs(m.SFI - med_s) < ws)
    bands.append([wd, ws, near.mean() * 100, (np.abs(m.d - med_d) < wd).mean() * 100, (np.abs(m.SFI - med_s) < ws).mean() * 100])
sheets['T4b_boundary_bands'] = pd.DataFrame(bands, columns=['dPPS_band_+-', 'SFI_band_+-', 'pct_near_either', 'pct_near_dPPS', 'pct_near_SFI'])
# bootstrap: re-estimate medians, keep each image's values -> threshold-induced state stability
same = np.zeros(len(m)); Bs = 2000
for _ in range(Bs):
    sel = rng.choice(pts, len(pts), replace=True); ii = np.concatenate([idx_by_pt[p] for p in sel])
    td, ts = m.d.values[ii].mean() * 0 + np.median(m.d.values[ii]), np.median(m.SFI.values[ii])
    same += (states(m.d.values, m.SFI.values, td, ts) == base_state)
stab = same / Bs
m['threshold_stability'] = stab
R['threshold_bootstrap'] = dict(mean_stability=stab.mean(), pct_images_stable_95=(stab >= .95).mean() * 100,
                                pct_images_stable_80=(stab >= .80).mean() * 100,
                                median_threshold_CI_dPPS=list(ci([np.median(m.d.values[np.concatenate([idx_by_pt[p] for p in rng.choice(pts, len(pts))])]) for _ in range(1000)])),
                                median_threshold_CI_SFI=list(ci([np.median(m.SFI.values[np.concatenate([idx_by_pt[p] for p in rng.choice(pts, len(pts))])]) for _ in range(1000)])))
sheets['T4c_stability_by_state'] = m.groupby('state').threshold_stability.describe().reset_index()

# --- 5. SFI weighting sensitivity & shared-component analysis
iou = m[['IoU_road', 'IoU_building', 'IoU_vegetation', 'IoU_sky']].values
R['zero_union_like_IoU_eq_1'] = {c: int((m[c] == 1).sum()) for c in ['IoU_road', 'IoU_building', 'IoU_vegetation', 'IoU_sky']}
R['IoU_eq_0'] = {c: int((m[c] == 0).sum()) for c in ['IoU_road', 'IoU_building', 'IoU_vegetation', 'IoU_sky']}
W = {'Equal 0.25 (main)': [.25, .25, .25, .25], 'Road+building only (0.5/0.5)': [.5, .5, 0, 0],
     'Built-structure emphasis (0.35/0.35/0.15/0.15)': [.35, .35, .15, .15], 'Building emphasis (0.2/0.4/0.2/0.2)': [.2, .4, .2, .2],
     'Excluding vegetation (1/3 road, building, sky)': [1 / 3, 1 / 3, 0, 1 / 3], 'Excluding vegetation and sky = road+building': [.5, .5, 0, 0]}
W.pop('Excluding vegetation and sky = road+building')
# present-classes mean (drop classes with IoU==1 treated as zero-union)
rows = []
base_sfi = m.SFI.values
for nm, w in W.items():
    s = iou @ np.array(w)
    st = states(m.d.values, s, med_d, np.median(s))
    rows.append([nm, *w, np.median(s), stats.spearmanr(s, base_sfi)[0], (st == base_state).mean() * 100, cohen_kappa_score(base_state, st),
                 stats.pearsonr(m.d, s)[0], stats.spearmanr(m.d, s)[0]])
iou_nz = np.where(iou == 1, np.nan, iou); s = np.nanmean(iou_nz, 1); s = np.where(np.isnan(s), 1, s)
st = states(m.d.values, s, med_d, np.median(s))
rows.append(['Equal weights, zero-union classes dropped', np.nan, np.nan, np.nan, np.nan, np.median(s), stats.spearmanr(s, base_sfi)[0],
             (st == base_state).mean() * 100, cohen_kappa_score(base_state, st), stats.pearsonr(m.d, s)[0], stats.spearmanr(m.d, s)[0]])
sheets['T5_SFI_weight_sensitivity'] = pd.DataFrame(rows, columns=['scheme', 'w_road', 'w_building', 'w_vegetation', 'w_sky', 'SFI_median',
                                                                  'spearman_with_main_SFI', 'same_state_pct', 'kappa', 'pearson_dPPS', 'spearman_dPPS'])
# correlations dPPS with each component (point bootstrap)
rows = []
for c in ['SFI', 'IoU_road', 'IoU_building', 'IoU_vegetation', 'IoU_sky']:
    b = cluster_boot(lambda x: [stats.pearsonr(x.d, x[c])[0], stats.spearmanr(x.d, x[c])[0]], 2000)
    rows.append([c, stats.pearsonr(m.d, m[c])[0], *ci(b[:, 0]), stats.spearmanr(m.d, m[c])[0], *ci(b[:, 1]), len(m)])
m['SFI_road_building'] = (m.IoU_road + m.IoU_building) / 2
b = cluster_boot(lambda x: [stats.pearsonr(x.d, x.SFI_road_building)[0], stats.spearmanr(x.d, x.SFI_road_building)[0]], 2000)
rows.append(['SFI road+building only', stats.pearsonr(m.d, m.SFI_road_building)[0], *ci(b[:, 0]), stats.spearmanr(m.d, m.SFI_road_building)[0], *ci(b[:, 1]), len(m)])
# partial Spearman controlling for vegetation and sky changes
def partial_spearman(x, y, Z):
    rx = stats.rankdata(x); ry = stats.rankdata(y); Zr = np.column_stack([stats.rankdata(z) for z in Z.T])
    ex = rx - LinearRegression().fit(Zr, rx).predict(Zr); ey = ry - LinearRegression().fit(Zr, ry).predict(Zr)
    return stats.pearsonr(ex, ey)[0]
Z = np.column_stack([m.GVI_after - m.GVI_before, m.SVF_after - m.SVF_before])
R['partial_spearman_dPPS_SFI_ctrl_dGVI_dSVF'] = partial_spearman(m.d.values, m.SFI.values, Z)
sheets['T6_dPPS_SFI_association'] = pd.DataFrame(rows, columns=['measure', 'pearson_r', 'r_CI_low', 'r_CI_high', 'spearman_rho', 'rho_CI_low', 'rho_CI_high', 'n'])

# --- 7. mechanism: by dPPS quintile
m['dPPS_quintile'] = pd.qcut(m.d, 5, labels=['Q1 (lowest)', 'Q2', 'Q3', 'Q4', 'Q5 (highest)'])
agg = {'d': 'mean', 'SFI': 'mean', 'IoU_road': 'mean', 'IoU_building': 'mean', 'IoU_vegetation': 'mean', 'IoU_sky': 'mean'}
for f in ['HWR', 'GVI', 'BE', 'TFP', 'SVF']:
    m['delta_' + f] = m[f + '_after'] - m[f + '_before']; agg['delta_' + f] = 'mean'
sheets['T7_mechanism_by_dPPS_quintile'] = m.groupby('dPPS_quintile').agg(agg).reset_index()

# --- 8. low building IoU explanation
m['BE_before_bin'] = pd.cut(m.BE_before, [-1e-9, 0.01, 0.05, 0.10, 0.20, 1], labels=['<1%', '1-5%', '5-10%', '10-20%', '>=20%'])
sheets['T8_building_IoU_by_baseline_BE'] = m.groupby('BE_before_bin').agg(n=('IoU_building', 'size'), IoU_building_mean=('IoU_building', 'mean'),
    IoU_building_median=('IoU_building', 'median'), pct_IoU0=('IoU_building', lambda x: (x == 0).mean() * 100),
    BE_change_mean=('delta_BE', 'mean'), GVI_change_mean=('delta_GVI', 'mean')).reset_index()
R['building'] = dict(IoU_mean=m.IoU_building.mean(), IoU_median=m.IoU_building.median(), pct_zero=(m.IoU_building == 0).mean() * 100,
                     BE_before_median=m.BE_before.median(), BE_after_median=m.BE_after.median(),
                     spearman_IoU_vs_BEbefore=stats.spearmanr(m.IoU_building, m.BE_before)[0],
                     pct_BE_before_lt_5=(m.BE_before < .05).mean() * 100)

# ---------------------------------------------------------------- 9. PPS model evaluation
t = MOD400.copy(); y = t.target; g = t.image.str.split('_').str[0]
cvr = []
for rep in range(1):
    for tr_i, te_i in GroupKFold(5).split(t, y, g):
        lr = LinearRegression().fit(t.iloc[tr_i][F], y.iloc[tr_i]); p = lr.predict(t.iloc[te_i][F]); yy = y.iloc[te_i]
        cvr.append([1 - ((yy - p) ** 2).sum() / ((yy - yy.mean()) ** 2).sum(), np.abs(yy - p).mean(), np.sqrt(((yy - p) ** 2).mean()), stats.spearmanr(yy, p)[0]])
cvr = np.array(cvr)
tr_ids = pd.read_csv(f"{IN}/grouped_80_20/train_image_ids.csv").iloc[:, 0]
te_ids = pd.read_csv(f"{IN}/grouped_80_20/test_image_ids.csv").iloc[:, 0]
A = t[t.image.isin(tr_ids)]; Bt = t[t.image.isin(te_ids)]
lr = LinearRegression().fit(A[F], A.target); p = lr.predict(Bt[F]); yy = Bt.target
R['pps_model'] = dict(n_train=len(A), n_test=len(Bt), n_groups=int(g.nunique()),
                      holdout=dict(R2=1 - ((yy - p) ** 2).sum() / ((yy - yy.mean()) ** 2).sum(), MAE=np.abs(yy - p).mean(),
                                   RMSE=np.sqrt(((yy - p) ** 2).mean()), Spearman=stats.spearmanr(yy, p)[0]),
                      coef_reproduced=bool(np.allclose(lr.coef_, [COEF[f] for f in F], atol=1e-6)),
                      grouped5fold_all400=dict(R2_mean=cvr[:, 0].mean(), R2_sd=cvr[:, 0].std(ddof=1), MAE=cvr[:, 1].mean(), RMSE=cvr[:, 2].mean(), Spearman=cvr[:, 3].mean()),
                      target_sd=float(y.std()), target_mean=float(y.mean()), standardized_coef={f: COEF[f] * float(t[f].std(ddof=0)) for f in F},
                      train_R2=float(lr.score(A[F], A.target)), model=MODEL, intercept=INTERCEPT, coefficients=COEF)
# bootstrap CI for hold-out R2 / MAE
bb = []
for _ in range(2000):
    ii = rng.integers(0, len(Bt), len(Bt)); a_, b_ = yy.values[ii], p[ii]
    bb.append([1 - ((a_ - b_) ** 2).sum() / ((a_ - a_.mean()) ** 2).sum(), np.abs(a_ - b_).mean()])
R['pps_model']['holdout_R2_CI'] = list(ci(np.array(bb)[:, 0])); R['pps_model']['holdout_MAE_CI'] = list(ci(np.array(bb)[:, 1]))

# ---------------------------------------------------------------- 10. Bradley-Terry diagnostics
sv = (SV_DEDUP if MODEL == 'dedup' else SV_ALL).copy()
R['survey_duplicates'] = dict(duplicate_groups=DUP_GROUPS, n_sheets=int(SV_ALL.sheet.nunique()), n_unique_sheets=len(KEEP), n_rows_all=len(SV_ALL), n_rows_dedup=len(SV_DEDUP), distinct_tasks=int(SV_DEDUP.task.nunique()), pairs_planned=10000, pairs_covered=int(SV_DEDUP.k.nunique()))
R['survey'] = dict(n_judgments=len(sv), n_source_files=int(sv['来源文件'].nunique()),
                   left_wins=int((sv.winner == sv.imageA).sum()))
R['survey']['left_win_pct'] = R['survey']['left_wins'] / len(sv) * 100
R['survey']['left_binom_p'] = float(stats.binomtest(R['survey']['left_wins'], len(sv), .5).pvalue)
imgs = sorted(set(sv.imageA) | set(sv.imageB)); ix = {k: i for i, k in enumerate(imgs)}
A_ = sv.imageA.map(ix).values; B_ = sv.imageB.map(ix).values; Wn = np.where(sv.winner == sv.imageA, A_, B_); L = np.where(sv.winner == sv.imageA, B_, A_)
expo = np.bincount(np.r_[A_, B_], minlength=len(imgs))
R['survey'].update(n_images=len(imgs), exposures_min=int(expo.min()), exposures_median=float(np.median(expo)), exposures_max=int(expo.max()),
                   n_unique_pairs=int(len(set(map(tuple, np.sort(np.c_[A_, B_], 1))))))
# connectivity (union-find)
par = list(range(len(imgs)))
def f_(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for a, b in zip(A_, B_): par[f_(a)] = f_(b)
R['survey']['connected_components'] = len({f_(i) for i in range(len(imgs))})
# strongly connected? check every image has >=1 win and >=1 loss
wins = np.bincount(Wn, minlength=len(imgs)); losses = np.bincount(L, minlength=len(imgs))
R['survey']['images_without_win'] = int((wins == 0).sum()); R['survey']['images_without_loss'] = int((losses == 0).sum())

def fit_bt(Wn, L, n, iters=2000):
    w = np.bincount(Wn, minlength=n).astype(float); p = np.ones(n)
    for _ in range(iters):
        denom = np.zeros(n); s = 1 / (p[Wn] + p[L])
        np.add.at(denom, Wn, s); np.add.at(denom, L, s)
        p_new = (w + 1e-9) / denom; p_new /= np.exp(np.mean(np.log(p_new)))
        if np.max(np.abs(p_new - p)) < 1e-10: p = p_new; break
        p = p_new
    return np.log(p)
theta = fit_bt(Wn, L, len(imgs))
prob = 1 / (1 + np.exp(-(theta[Wn] - theta[L])))
R['survey']['bt_in_sample_accuracy'] = float((prob > .5).mean()); R['survey']['bt_mean_loglik'] = float(np.log(prob).mean())
mod_bt = MOD400.set_index('image').target.reindex(imgs)
R['survey']['corr_with_stored_bt_raw'] = float(np.corrcoef(theta, mod_bt)[0, 1])
R['survey']['spearman_with_stored_bt_raw'] = float(stats.spearmanr(theta, mod_bt)[0])
# split-half reliability by source file (task package)
files = sv['sheet'].values; uf = np.unique(files); sh = []
for _ in range(200):
    h = rng.permutation(uf)[: len(uf) // 2]; msk = np.isin(files, h)
    t1_ = fit_bt(Wn[msk], L[msk], len(imgs), 500); t2_ = fit_bt(Wn[~msk], L[~msk], len(imgs), 500)
    r = stats.spearmanr(t1_, t2_)[0]; sh.append(r)
sh = np.array(sh); R['survey']['split_half_spearman_mean'] = float(sh.mean()); R['survey']['split_half_spearman_CI'] = list(ci(sh))
R['survey']['spearman_brown_full'] = float((2 * sh.mean()) / (1 + sh.mean()))
# 10-fold held-out judgment prediction accuracy
_fs = dict(zip(np.unique(files), rng.integers(0, 10, len(np.unique(files))))); folds = np.array([_fs[f] for f in files]); acc = []
for k_ in range(10):
    trm = folds != k_; th = fit_bt(Wn[trm], L[trm], len(imgs), 800)
    acc.append(((th[Wn[~trm]] - th[L[~trm]]) > 0).mean())
R['survey']['bt_heldout_accuracy_10fold'] = float(np.mean(acc))
# mapping of BT to 1000-centred scale
R['survey']['target_mean'] = float(MOD400.target.mean()); R['survey']['target_sd'] = float(MOD400.target.std())
R['survey']['target_corr_with_published_target'] = float(np.corrcoef(MOD400.target, MOD400.bt_score_mapped_to_elo)[0, 1]); R['survey']['target_spearman_with_published_target'] = float(stats.spearmanr(MOD400.target, MOD400.bt_score_mapped_to_elo)[0])

# ---------------------------------------------------------------- 11. clustering diagnostics
# Published street types were produced by k-means (k=4) on five standardised semantic-share variables
# (AESOP 过程信息表格/聚类结果_含标签.xlsx); verified identical to the Cluster column used in all analyses.
CL = f"{IN}/street_type_clustering_2154.xlsx"
cx = pd.read_excel(CL); cx['b'] = cx['图片名称'].str.replace('seg_', '').str.replace('.jpg', '')
ccols = ['天空开敞度', '绿视率', '建筑围合度', '道路宽广度', '交通设施']
lab = sc.set_index(sc.base_name.astype(str)).Cluster
R['cluster_label_ARI_vs_analysis'] = float(adjusted_rand_score(cx.b.map(lab), cx.Cluster))
R['calibration_400_by_cluster'] = cx[cx['是否抽样'] == 1].Cluster.value_counts().sort_index().to_dict()
X = StandardScaler().fit_transform(cx[ccols].values)
cl_rows = []
for kk in range(2, 9):
    km = KMeans(kk, random_state=42, n_init=10).fit(X)
    cl_rows.append([kk, km.inertia_, silhouette_score(X, km.labels_)])
R['silhouette_published_labels'] = float(silhouette_score(X, cx.Cluster.values))
R['kmeans_k4_reproduction_ARI'] = float(adjusted_rand_score(cx.Cluster, KMeans(4, random_state=42, n_init=10).fit(X).labels_))
sheets['T9_cluster_diagnostics'] = pd.DataFrame(cl_rows, columns=['k', 'inertia_WSS', 'silhouette'])
sheets['T9b_cluster_centres'] = cx.groupby('Cluster')[ccols].mean().rename(columns=dict(zip(ccols, ['sky_share', 'vegetation_share', 'building_share', 'road_share', 'traffic_facility_share']))).reset_index()

# ---------------------------------------------------------------- 10b. inter-judge agreement & position-adjusted BT
sv['k'] = sv.imageA + '|' + sv.imageB
rep = sv.groupby('k').agg(n=('winner', 'size'), a=('winner', lambda x: (x == x.iloc[0]).sum()))
multi = rep[rep.n >= 2]
# pairwise agreement among judges of the same pair
agree_pairs = sum(a * (a - 1) / 2 + (n - a) * (n - a - 1) / 2 for n, a in zip(multi.n, multi.a)); tot_pairs = sum(n * (n - 1) / 2 for n in multi.n)
R['survey']['pairs_planned'] = 10000; R['survey']['distinct_pairs_judged_in_planned_order'] = int(sv.k.nunique())
R['survey']['pairs_judged_by_2plus'] = int(len(multi)); R['survey']['inter_judge_pairwise_agreement'] = float(agree_pairs / tot_pairs)
# position-adjusted BT: logistic regression with image indicators and an intercept for left position
from sklearn.linear_model import LogisticRegression
from scipy.sparse import csr_matrix
rows_ = np.r_[np.arange(len(sv)), np.arange(len(sv))]; cols_ = np.r_[A_, B_]; vals_ = np.r_[np.ones(len(sv)), -np.ones(len(sv))]
Xs = csr_matrix((vals_, (rows_, cols_)), shape=(len(sv), len(imgs))); yl = (sv.winner == sv.imageA).astype(int).values
lg = LogisticRegression(C=1e4, fit_intercept=True, max_iter=5000).fit(Xs, yl)
R['survey']['left_position_logit'] = float(lg.intercept_[0]); R['survey']['left_position_odds_ratio'] = float(np.exp(lg.intercept_[0]))
R['survey']['spearman_BT_with_vs_without_position_term'] = float(stats.spearmanr(lg.coef_[0], theta)[0])
R['survey']['per_image_left_share_mean_sd'] = [float((np.bincount(A_, minlength=len(imgs)) / expo).mean()), float((np.bincount(A_, minlength=len(imgs)) / expo).std())]
# ---------------------------------------------------------------- 12. N-run / K-step on the corrected scale
K = pd.read_excel(f"{IN}/iteration/K_analysis_ready_long.xlsx"); N = pd.read_excel(f"{IN}/iteration/N_analysis_ready_long.xlsx")
def pps_orig_raw(d):
    return INTERCEPT_ORIG + sum(c * d[k] for k, c in COEF_ORIG.items())
for D in (K, N):
    assert np.allclose(pps_orig_raw(D), D.BT_score)   # published N/K scores = original formula on untransformed HWR/RWW
    D['P_pub'] = D.BT_score; D['P'] = pps(D, True); D['Q'] = D.Quadrant_class.map(QMAP)
base = K[K.iter == 0].set_index('ID').P
mm = m.set_index('image')
R['nk_scale_check'] = dict(iter0_vs_onestep_before_corr_corrected=float(np.corrcoef(base, mm.proxy_score_before.reindex(base.index))[0, 1]),
                           iter0_vs_onestep_before_mae_corrected=float(np.abs(base - mm.proxy_score_before.reindex(base.index)).mean()),
                           iter0_vs_onestep_before_corr_published=float(np.corrcoef(K[K.iter == 0].set_index('ID').P_pub, mm.proxy_score_before.reindex(base.index))[0, 1]))
Q = K.drop_duplicates('ID').set_index('ID').Q
R['diag160'] = dict(by_state=Q.value_counts().to_dict(), by_source=K.drop_duplicates('ID').Sample_source.value_counts().to_dict(),
                    by_cluster=K.drop_duplicates('ID').Street_type.value_counts().to_dict())

def nk_metrics(col):
    out = {}
    P = N.pivot_table(index='ID', columns='seed', values=col); S = N.pivot_table(index='ID', columns='seed', values='SFI')
    b0 = K[K.iter == 0].set_index('ID')[col]; D_ = P.sub(b0, axis=0)
    out['N_median_SD_PPS'] = float(P.std(axis=1).median()); out['N_median_SD_SFI'] = float(S.std(axis=1).median())
    hh = (D_ >= med_d) & (S >= med_s)
    # state of each seed output and agreement with the input's one-step state
    st = pd.DataFrame(np.where((D_ >= med_d) & (S >= med_s), 'HH', np.where((D_ >= med_d), 'HL', np.where(S >= med_s, 'LH', 'LL'))), index=D_.index, columns=D_.columns)
    agree = st.eq(Q.reindex(st.index), axis=0).mean(axis=1)
    out['N_any_HH_by_state'] = hh.any(axis=1).groupby(Q).mean().to_dict()
    out['N_share_seeds_same_state_by_state'] = agree.groupby(Q).mean().to_dict()
    out['N_share_seeds_same_state_overall'] = float(agree.mean())
    out['N_pct_inputs_majority_same_state'] = float((agree > .5).mean() * 100)
    out['N_max_minus_seed0_by_state'] = (P.max(axis=1) - P[0]).groupby(Q).mean().to_dict()
    out['N_max_minus_mean_by_state'] = (P.max(axis=1) - P.mean(axis=1)).groupby(Q).mean().to_dict()
    kp = K.pivot_table(index='ID', columns='iter', values=col); ks = K.pivot_table(index='ID', columns='iter', values='SFI')
    out['K_mean_PPS_by_iter'] = kp.mean().to_dict(); out['K_mean_SFI_by_iter'] = ks.mean().to_dict()
    out['K_d_iter0_1'] = float((kp[1] - kp[0]).mean()); out['K_d_iter1_5'] = float((kp[5] - kp[1]).mean())
    bb = []
    ids = kp.index.values
    for _ in range(3000):
        ii = rng.choice(len(ids), len(ids)); bb.append([(kp[1] - kp[0]).values[ii].mean(), (kp[5] - kp[1]).values[ii].mean(), (ks[1] - ks[0]).values[ii].mean(), (ks[5] - ks[1]).values[ii].mean()])
    bb = np.array(bb)
    out['K_d_iter0_1_CI'] = list(ci(bb[:, 0])); out['K_d_iter1_5_CI'] = list(ci(bb[:, 1]))
    out['K_dSFI_iter0_1'] = float((ks[1] - ks[0]).mean()); out['K_dSFI_iter0_1_CI'] = list(ci(bb[:, 2]))
    out['K_dSFI_iter1_5'] = float((ks[5] - ks[1]).mean()); out['K_dSFI_iter1_5_CI'] = list(ci(bb[:, 3]))
    out['K_net_1_5_by_state'] = (kp[5] - kp[1]).groupby(Q).mean().to_dict()
    out['K_pct_positive_net_1_5_by_state'] = ((kp[5] - kp[1]) > 0).groupby(Q).mean().to_dict()
    out['K_peak_minus_iter1_by_state'] = (kp[[1, 2, 3, 4, 5]].max(axis=1) - kp[1]).groupby(Q).mean().to_dict()
    out['K_dSFI_1_5_by_state'] = (ks[5] - ks[1]).groupby(Q).mean().to_dict()
    k5 = (kp[5] - kp[0] >= med_d) & (ks[5] >= med_s); out['K_HH_at_iter5_by_state'] = k5.groupby(Q).mean().to_dict()
    # per-state bootstrap CI (input level) for key path quantities
    ci_tab = {}
    for q in ['HH', 'HL', 'LH', 'LL']:
        ii0 = np.where(Q.reindex(kp.index).values == q)[0]
        vals = dict(N_anyHH=hh.any(axis=1).reindex(kp.index).values[ii0].astype(float), K_net15=(kp[5] - kp[1]).values[ii0])
        ci_tab[q] = {k: [float(v.mean()), *map(float, ci([v[rng.integers(0, len(v), len(v))].mean() for _ in range(3000)]))] for k, v in vals.items()}
    out['state_CI'] = ci_tab
    return out
R['NK_published_scale'] = nk_metrics('P_pub') if MODEL == 'original' else 'see original-model run'
R['NK_corrected_scale'] = nk_metrics('P')
# strata of the 160 under the current model
_st_now = m.set_index('image').state
R['diag160_state_now_vs_stratum'] = pd.crosstab(Q, _st_now.reindex(Q.index)).to_dict()

# per-iteration table for figure regeneration
kt = K.groupby(['Q', 'iter']).agg(PPS=('P', 'mean'), SFI=('SFI', 'mean')).reset_index()
sheets['T10_K_by_state_iter_corrected'] = kt
nt = N.assign(dP=N.P - N.ID.map(base)).groupby('ID').agg(Q=('Q', 'first'), PPS_mean=('P', 'mean'), PPS_sd=('P', 'std'), SFI_mean=('SFI', 'mean'), SFI_sd=('SFI', 'std'), dPPS_max=('dP', 'max')).reset_index()
sheets['T11_N_per_input_corrected'] = nt
K[['ID', 'Q', 'iter', 'P_pub', 'P', 'SFI', 'IoU_road', 'IoU_building', 'IoU_vegetation', 'IoU_sky']].to_csv(f"{OUT}/K_long_{MODEL}.csv", index=False)
N[['ID', 'Q', 'seed', 'P_pub', 'P', 'SFI', 'IoU_road', 'IoU_building', 'IoU_vegetation', 'IoU_sky']].to_csv(f"{OUT}/N_long_{MODEL}.csv", index=False)
m.to_csv(f"{OUT}/onestep_1754_with_states_{MODEL}.csv", index=False)

# ---------------------------------------------------------------- write
with pd.ExcelWriter(f"{OUT}/R1_statistics_tables_{MODEL}.xlsx") as w:
    for k_, v in sheets.items(): v.to_excel(w, sheet_name=k_[:31], index=False)
def conv(o):
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, tuple): return list(o)
    return str(o)
json.dump(R, open(f"{OUT}/R1_statistics_summary_{MODEL}.json", 'w'), indent=1, ensure_ascii=False, default=conv)
print('done')
