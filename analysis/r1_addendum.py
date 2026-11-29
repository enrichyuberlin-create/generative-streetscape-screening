# -*- coding: utf-8 -*-
"""Additional analyses for the revision.

Run after r1_main.py (MODEL=dedup), from the repository root:
    python analysis/r1_addendum.py
Writes data/derived/R1_addendum_summary.json.

1. Boundary rule: share of the 1,754 one-step outputs within one N-run SD of either
   median threshold, and share needing a confirming N-run (boundary or high/high).
2. Short N-run: agreement of the k-seed majority state (k = 1, 2, 3, 5) with the
   10-seed majority state, 160 diagnostic inputs.
3. Input-level share of N-run variance (between-input variance / total).
4. Calibration uncertainty: PPS refitted on 2,000 point-grouped bootstrap resamples of the
   316 training images; mean dPPS, BE+HWR contribution and archived-minus-control difference.
5. Cross-configuration stability: archived states vs the 40-input re-runs (Table S12); archived and re-run values
   both from the common re-segmentation; half agreement = same side of the 40-input median.
6. Informal check: leave-one-rater-out range.
7. Input-level bootstrap intervals for two Table S11 columns.
"""
import os, json, glob
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

os.environ.setdefault('MODEL', 'dedup')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
src = open(os.path.join(HERE, 'r1_main.py'), encoding='utf8').read().splitlines()
end = [i for i, l in enumerate(src) if l.startswith('def ci(')][0]
G = {'__file__': os.path.join(HERE, 'r1_main.py'), '__name__': 'r1_main_header'}
exec('\n'.join(src[:end]), G)          # model coefficients, pps(), training set _A, F
F, COEF, pps, _A, HWR_P99, RWW_P99 = G['F'], G['COEF'], G['pps'], G['_A'], G['HWR_P99'], G['RWW_P99']
DER = os.path.join(ROOT, 'data', 'derived'); INP = os.path.join(ROOT, 'data', 'input')
rng = np.random.default_rng(20261129)
ci = lambda a: [float(x) for x in np.percentile(a, [2.5, 97.5])]
R = {}

o = pd.read_csv(os.path.join(DER, 'onestep_1754_with_states_dedup.csv'))
o['img'] = o.image.str.replace('.jpg', '', regex=False)
med_d, med_s = float(o.d.median()), float(o.SFI.median())

# ---------------------------------------------------------------- N-run / K-step (paper definitions)
N = pd.read_csv(os.path.join(DER, 'N_long_dedup.csv')); K = pd.read_csv(os.path.join(DER, 'K_long_dedup.csv'))
base = K[K.iter == 0].set_index('ID').P
P = N.pivot_table(index='ID', columns='seed', values='P'); S = N.pivot_table(index='ID', columns='seed', values='SFI')
D = P.sub(base.reindex(P.index), axis=0)
Q = N.drop_duplicates('ID').set_index('ID').Q.reindex(P.index)
sd_p, sd_s = float(P.std(axis=1).median()), float(S.std(axis=1).median())
st = pd.DataFrame(np.where((D >= med_d) & (S >= med_s), 'HH', np.where(D >= med_d, 'HL', np.where(S >= med_s, 'LH', 'LL'))), index=D.index, columns=D.columns)

# 1. boundary rule
nearP = (o.d - med_d).abs() <= sd_p; nearS = (o.SFI - med_s).abs() <= sd_s
bnd = nearP | nearS; conf = bnd | (o.state == 'HH')
R['boundary_rule'] = dict(sd_PPS=sd_p, sd_SFI=sd_s, near_either_pct=100 * float(bnd.mean()), near_dPPS_pct=100 * float(nearP.mean()),
                          near_SFI_pct=100 * float(nearS.mean()), boundary_or_HH_n=int(conf.sum()), boundary_or_HH_pct=100 * float(conf.mean()),
                          resolved_by_one_step_pct=100 * float((~conf).mean()))

# 2. short N-run: k-seed majority vs 10-seed majority (ties broken by the state of the k-seed mean)
def majority(cols):
    sub = st[cols]; Dm = D[cols].mean(axis=1); Sm = S[cols].mean(axis=1)
    mean_state = np.where((Dm >= med_d) & (Sm >= med_s), 'HH', np.where(Dm >= med_d, 'HL', np.where(Sm >= med_s, 'LH', 'LL')))
    out = []
    for i, (idx, row) in enumerate(sub.iterrows()):
        vc = row.value_counts()
        top = vc[vc == vc.max()].index.tolist()
        out.append(top[0] if len(top) == 1 else (mean_state[i] if mean_state[i] in top else sorted(top)[0]))
    return pd.Series(out, index=sub.index)
m10 = majority(list(range(10)))
R['short_Nrun_agreement_with_10seed_majority_pct'] = {k: 100 * float((majority(list(range(k))) == m10).mean()) for k in (1, 2, 3, 5)}

# 3. between-input share of N-run variance
def between_share(M):
    w = M.var(axis=1).mean(); b = M.mean(axis=1).var(); return float(b / (b + w))
R['Nrun_between_input_variance_share'] = dict(dPPS=between_share(D), SFI=between_share(S))

# 7. Table S11 intervals (input-level bootstrap, 3,000 resamples)
agree = st.eq(Q, axis=0).mean(axis=1)
kp = K.pivot_table(index='ID', columns='iter', values='P'); ks = K.pivot_table(index='ID', columns='iter', values='SFI')
dS15 = (ks[5] - ks[1]); Qk = K.drop_duplicates('ID').set_index('ID').Q.reindex(ks.index)
s11 = {}
for q in ['HH', 'HL', 'LH', 'LL']:
    a = agree[Q == q].values * 100; b = dS15[Qk == q].values
    s11[q] = dict(seeds_same_state_pct=[float(a.mean()), *ci([a[rng.integers(0, len(a), len(a))].mean() for _ in range(3000)])],
                  K_dSFI_1_5=[float(b.mean()), *ci([b[rng.integers(0, len(b), len(b))].mean() for _ in range(3000)])])
R['S11_intervals'] = s11

# ---------------------------------------------------------------- 4. calibration uncertainty
def Xmean(df, suf):
    return pd.DataFrame({k: df[f'{k}_{suf}'] for k in F})            # onestep table is on the modelling scale
dX = (Xmean(o, 'after') - Xmean(o, 'before')).mean()
c = pd.read_csv(os.path.join(INP, 'control_metrics.csv'))
def Xraw(df, suf):
    x = pd.DataFrame({k: df[f'{k}_{suf}'] for k in F})
    x['HWR'] = np.log1p(x['HWR'].clip(0, HWR_P99)); x['RWW'] = np.log1p(x['RWW'].clip(0, RWW_P99)); return x
cm, cc = c[c.condition == 'main'].set_index('image'), c[c.condition == 'CTRL_neutral_noLoRA'].set_index('image')
cc = cc.reindex(cm.index)
dX_diff = ((Xraw(cm, 'after') - Xraw(cm, 'before')) - (Xraw(cc, 'after') - Xraw(cc, 'before'))).mean()
A = _A.reset_index(drop=True); g = A.image.str.split('_').str[0].values; pts = np.unique(g)
idx_by_pt = {p: np.where(g == p)[0] for p in pts}
res = []
for _ in range(2000):
    s_ = rng.choice(pts, len(pts), replace=True); ii = np.concatenate([idx_by_pt[p] for p in s_])
    lr = LinearRegression().fit(A[F].values[ii], A.target.values[ii]); cf = dict(zip(F, lr.coef_))
    res.append([sum(cf[k] * dX[k] for k in F), cf['BE'] * dX['BE'] + cf['HWR'] * dX['HWR'], sum(cf[k] * dX_diff[k] for k in F)])
res = np.array(res)
X = A[F].values
vif = {k: float(1 / (1 - LinearRegression().fit(np.delete(X, i, 1), X[:, i]).score(np.delete(X, i, 1), X[:, i]))) for i, k in enumerate(F)}
R['calibration_uncertainty'] = dict(n_train_images=int(len(A)), n_train_points=int(len(pts)), B=2000,
    mean_dPPS=[float(sum(COEF[k] * dX[k] for k in F)), *ci(res[:, 0])],
    BE_plus_HWR=[float(COEF['BE'] * dX['BE'] + COEF['HWR'] * dX['HWR']), *ci(res[:, 1])],
    archived_minus_control=[float(sum(COEF[k] * dX_diff[k] for k in F)), *ci(res[:, 2])],
    archived_minus_control_positive_share=float((res[:, 2] > 0).mean()),
    corr_BE_HWR_train=float(np.corrcoef(A.BE, A.HWR)[0, 1]), VIF=vif)

# ---------------------------------------------------------------- 5. cross-configuration stability (40 inputs)
def dpps_raw(df):
    return pps(pd.DataFrame({k: df[f'{k}_after'] for k in F}), True) - pps(pd.DataFrame({k: df[f'{k}_before'] for k in F}), True)
c['dPPS'] = dpps_raw(c)
cross = {}
for cond in ['CAL_main_CN_on', 'CAL_main_CN_off']:
    # states from the archived one-step classification; archived values from the common re-segmentation (Table S12)
    arch = c[c.condition == 'main'][['image', 'dPPS', 'SFI']].rename(columns={'dPPS': 'd', 'SFI': 'SFI_arch'})
    r = c[c.condition == cond].merge(arch, on='image').merge(o[['img', 'state']], left_on='image', right_on='img')
    tab = r.groupby('state').agg(n=('d', 'size'), dPPS_archived=('d', 'mean'), dPPS_rerun=('dPPS', 'mean'), SFI_archived=('SFI_arch', 'mean'), SFI_rerun=('SFI', 'mean'))
    cross[cond] = dict(by_archived_state=tab.round(4).to_dict(orient='index'),
                       spearman_dPPS=float(stats.spearmanr(r.d, r.dPPS)[0]), spearman_SFI=float(stats.spearmanr(r.SFI_arch, r.SFI)[0]),
                       half_agreement_dPPS_pct=100 * float(((r.d >= r.d.median()) == (r.dPPS >= r.dPPS.median())).mean()),
                       half_agreement_SFI_pct=100 * float(((r.SFI_arch >= r.SFI_arch.median()) == (r.SFI >= r.SFI.median())).mean()),
                       mean_dPPS=float(r.dPPS.mean()), mean_SFI=float(r.SFI.mean()), mean_dPPS_archived=float(r.d.mean()), mean_SFI_archived=float(r.SFI_arch.mean()))
on, off = cross['CAL_main_CN_on'], cross['CAL_main_CN_off']
frac = (on['mean_SFI'] - on['mean_SFI_archived']) / (on['mean_SFI'] - off['mean_SFI'])
cross['frontier_interpolated_dPPS_at_archived_SFI'] = float(on['mean_dPPS'] + frac * (off['mean_dPPS'] - on['mean_dPPS']))
R['cross_configuration'] = cross

# ---------------------------------------------------------------- 6. informal check, leave one rater out
hc = os.path.join(ROOT, 'human_check')
d_ = pd.concat([pd.read_csv(f, encoding='utf-8-sig') for f in sorted(glob.glob(os.path.join(hc, 'responses', '*.csv')))])
key = pd.read_csv(os.path.join(hc, 'pair_key.csv')); gen = set(key.generated_file)
mm = d_[d_.kind == 'main'].copy(); mm['g'] = mm.chosen_file.isin(gen).astype(int); mm = mm.merge(key, left_on='pair', right_on='pair_id')
loo = []
for p_ in sorted(mm.pid.unique()):
    s_ = mm[mm.pid != p_]; pl = s_.groupby('pair').agg(g=('g', 'mean'), d=('dPPS', 'first'))
    loo.append(dict(share=float(s_.g.mean()), HH=float(s_[s_.state == 'HH'].g.mean()), rho_dPPS=float(stats.spearmanr(pl.g, pl.d)[0])))
L = pd.DataFrame(loo)
R['informal_leave_one_rater_out'] = {k: [float(L[k].min()), float(L[k].max())] for k in L.columns}

json.dump(R, open(os.path.join(DER, 'R1_addendum_summary.json'), 'w'), indent=1)
print(json.dumps(R, indent=1))
