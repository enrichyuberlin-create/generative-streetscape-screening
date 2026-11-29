"""Link pair-level preference (informal check) to walkway and HWR changes of the archived outputs.
Main measurement chain: data/derived/onestep_1754_with_states_dedup.csv (HWR, RWW on the winsorized log1p scale;
converted back to the raw ratio scale with expm1). Usage (from the repository root):
python human_check/link_informal_to_indicators.py human_check/results/pair_level_results.csv data/derived/onestep_1754_with_states_dedup.csv human_check/results/pair_level_with_indicator_change.csv"""
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
p = pd.read_csv(sys.argv[1]); d = pd.read_csv(sys.argv[2])
d["image_id"] = d.image.str.replace(".jpg", "", regex=False)
m = p.merge(d[["image_id", "HWR_before", "HWR_after", "RWW_before", "RWW_after"]], on="image_id")
for v in ["HWR", "RWW"]:
    for s in ["before", "after"]: m[f"{v}_{s}_raw"] = np.expm1(m[f"{v}_{s}"])
m["has_walkway"] = m.RWW_before_raw > 0.05
m["walkway_lost_half"] = m.has_walkway & (m.RWW_after_raw < 0.5 * m.RWW_before_raw)
cols = ["pair_id", "image_id", "state", "dPPS", "SFI", "share_prefer_generated", "HWR_before_raw", "HWR_after_raw",
        "RWW_before_raw", "RWW_after_raw", "has_walkway", "walkway_lost_half"]
m[cols].sort_values("share_prefer_generated").to_csv(sys.argv[3], index=False)
print(m[m.has_walkway].groupby("walkway_lost_half").share_prefer_generated.agg(["mean", "size"]))
