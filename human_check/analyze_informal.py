# -*- coding: utf-8 -*-
"""Analysis of the INFORMAL paired check (40 pairs; authors and friends). Descriptive use only.

Usage:  python analyze_informal.py <folder_with_returned_csv> answer_key_DO_NOT_SEND.csv <out_dir>

Pre-specified rules (fix these BEFORE looking at the data):
  Exclusion of a participant if ANY of:
    (E1) more than half of the attention checks failed (i.e. both of 2);
    (E2) median response time on main trials < 1,300 ms (the page enables a choice after 1,000 ms);
    (E3) the same side chosen on >= 90% of main trials.
  Duplicate files (same pid) are kept once (first file).
Outcomes:
  O1  share of main trials on which the generated image was preferred (two-way bootstrap: participants x pairs);
  O2  Spearman correlation, across the 80 pairs, between the pair-level preference share and dPPS (primary test of proxy transfer);
  O3  preference share by one-step joint state (HH, HL, LH, LL) and the contrasts high- vs low-dPPS and, within high dPPS, high- vs low-SFI;
  O4  repeat consistency (same image chosen on the swapped repeat);
  O5  (module B only) Spearman correlation between mean layout-similarity rating and SFI across pairs.
"""
import sys, os, glob, json
import numpy as np, pandas as pd
from scipy import stats

B = int(os.environ.get("NBOOT", 5000))
rng = np.random.default_rng(2026)

def load(folder):
    fs = sorted(glob.glob(os.path.join(folder, '*.csv')))
    ds, seen = [], set()
    for f in fs:
        d = pd.read_csv(f, encoding='utf-8-sig')
        pid = d.pid.iloc[0]
        if pid in seen: continue
        seen.add(pid); d['file'] = os.path.basename(f); ds.append(d)
    return pd.concat(ds, ignore_index=True), len(fs)

def main(folder, keyfile, out):
    os.makedirs(out, exist_ok=True)
    d, nfiles = load(folder)
    key = pd.read_csv(keyfile)
    gen = set(key.generated_file)
    # participant-level QC
    q = []
    for pid, g in d.groupby('pid'):
        att = g[g.kind == 'attention']
        fail = int((att.choice_side != att.instruct).sum())
        m = g[g.kind == 'main']
        q.append(dict(pid=pid, n_main=len(m), att_fail=fail, median_rt=float(m.rt_ms.median()),
                      side_max_share=float(m.choice_side.value_counts(normalize=True).max()),
                      age=g.age.iloc[0], background=g.background.iloc[0], haining=g.haining.iloc[0]))
    q = pd.DataFrame(q)
    q['E1'] = q.att_fail > (d[d.kind=='attention'].groupby('pid').size().max() / 2); q['E2'] = q.median_rt < 1300; q['E3'] = q.side_max_share >= 0.9
    q['excluded'] = q.E1 | q.E2 | q.E3 | (q.n_main < len(key))
    keep = set(q.loc[~q.excluded, 'pid'])
    m = d[(d.kind == 'main') & d.pid.isin(keep)].copy()
    m['chose_gen'] = m.chosen_file.isin(gen).astype(int)
    m = m.merge(key, left_on='pair', right_on='pair_id')
    P = sorted(m.pair.unique()); U = sorted(m.pid.unique())
    M = m.pivot_table(index='pid', columns='pair', values='chose_gen')  # participants x pairs
    k = key.set_index('pair_id').loc[P]
    R = {'n_files': nfiles, 'n_participants': int(len(q)), 'n_excluded': int(q.excluded.sum()),
         'exclusion_counts': {e: int(q[e].sum()) for e in ['E1', 'E2', 'E3']}, 'n_analysed': len(U), 'n_main_judgments': int(len(m))}

    def stat(Mb, kb):
        share = Mb.mean(axis=0)
        overall = float(np.nanmean(Mb.values))
        rho = stats.spearmanr(share.values, kb.dPPS.values)[0]
        rho_sfi = stats.spearmanr(share.values, kb.SFI.values)[0]
        by = {s: float(np.nanmean(Mb.values[:, (kb.state == s).values])) for s in ['HH', 'HL', 'LH', 'LL']}
        hiP = np.nanmean(Mb.values[:, kb.state.isin(['HH', 'HL']).values]); loP = np.nanmean(Mb.values[:, kb.state.isin(['LH', 'LL']).values])
        return [overall, rho, rho_sfi, by['HH'], by['HL'], by['LH'], by['LL'], hiP - loP, by['HH'] - by['HL']]
    names = ['share_prefer_generated', 'spearman_share_vs_dPPS', 'spearman_share_vs_SFI', 'share_HH', 'share_HL', 'share_LH', 'share_LL',
             'diff_highdPPS_minus_lowdPPS', 'diff_HH_minus_HL']
    est = stat(M, k)
    boots = []
    for _ in range(B):  # two-way bootstrap: resample participants and pairs
        pi = rng.integers(0, len(U), len(U)); qi = rng.integers(0, len(P), len(P))
        boots.append(stat(M.iloc[pi, qi], k.iloc[qi]))
    boots = np.array(boots)
    R['estimates'] = {n: dict(est=float(e), ci=[float(np.nanpercentile(boots[:, i], 2.5)), float(np.nanpercentile(boots[:, i], 97.5))]) for i, (n, e) in enumerate(zip(names, est))}
    # pair-level table
    pt = k.copy(); pt['share_prefer_generated'] = M.mean(axis=0).values; pt['n_raters'] = M.notna().sum(axis=0).values
    pt.to_csv(os.path.join(out, 'pair_level_results.csv'))
    # repeat consistency
    rep = d[(d.kind == 'repeat') & d.pid.isin(keep)]
    first = d[(d.kind == 'main') & d.pid.isin(keep)].set_index(['pid', 'pair']).chosen_file
    same = [first.get((r.pid, r.pair)) == r.chosen_file for r in rep.itertuples()]
    R['repeat_consistency'] = float(np.mean(same)) if same else None
    # by background
    bg = m.merge(q[['pid', 'background']], on='pid', suffixes=('', '_q'))
    R['share_by_background'] = bg.groupby('background_q').chose_gen.agg(['mean', 'size']).round(4).to_dict('index')
    # module B
    if 'layout_similarity' in d and d.layout_similarity.notna().any():
        lb = d[(d.kind == 'main') & d.pid.isin(keep)].groupby('pair').layout_similarity.mean().loc[P]
        R['moduleB_spearman_similarity_vs_SFI'] = float(stats.spearmanr(lb.values, k.SFI.values)[0])
    q.to_csv(os.path.join(out, 'participant_qc.csv'), index=False)
    json.dump(R, open(os.path.join(out, 'humaneval_summary.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(R, indent=1, ensure_ascii=False))

if __name__ == '__main__':
    main(*sys.argv[1:4])
