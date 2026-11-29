"""Walkway and image-based HWR changes after one-step generation (Section 5.3, R1 v2).
Main chain: data/derived/onestep_1754_with_states_dedup.csv (log1p scale -> expm1 to raw ratios).
Common re-segmentation: data/input/control_metrics.csv (raw ratios; archived 'main' vs 'CTRL_neutral_noLoRA')."""
import os, numpy as np, pandas as pd
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def summ(hb, ha, rb, ra, label):
    w = rb > 0.05
    print(f"{label}: HWR fell {100*(ha < hb).mean():.1f}% (median {hb.median():.3f} -> {ha.median():.3f}); "
          f"inputs with walkway {w.sum()}; RWW fell by > half {100*(ra < 0.5*rb)[w].mean():.1f}%; RWW_after < 0.01 {100*(ra < 0.01)[w].mean():.1f}%")
d = pd.read_csv(os.path.join(REPO, "data", "derived", "onestep_1754_with_states_dedup.csv"))
summ(np.expm1(d.HWR_before), np.expm1(d.HWR_after), np.expm1(d.RWW_before), np.expm1(d.RWW_after), "main chain")
c = pd.read_csv(os.path.join(REPO, "data", "input", "control_metrics.csv"), encoding="utf-8-sig")
for cond in ["main", "CTRL_neutral_noLoRA"]:
    x = c[c.condition == cond]; summ(x.HWR_before, x.HWR_after, x.RWW_before, x.RWW_after, "re-segmented " + cond)
