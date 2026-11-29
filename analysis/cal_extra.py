import os as _os
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
IN = _os.path.join(REPO, "data", "input"); DER = _os.path.join(REPO, "data", "derived")
import json, pandas as pd,numpy as np
from scipy import stats
S=json.load(open(_os.path.join(DER,'R1_statistics_summary_dedup.json')))['pps_model']
COEF=S['coefficients']; IC=S['intercept']; F=list(COEF); P99={'HWR':2.230711,'RWW':29.321181}
d=pd.read_csv(_os.path.join(IN,'control_metrics.csv'))
def pps(x,suf):
    s=IC
    for f in F:
        v=x[f+suf]
        if f in P99: v=np.log1p(v.clip(0,P99[f]))
        s=s+COEF[f]*v
    return s
d['dPPS']=pps(d,'_after')-pps(d,'_before')
g=lambda c: d[d.condition==c].set_index('image')
cal=g('CAL_main_CN_on'); ix=cal.index
ct,off,offn,mn=[g(c).reindex(ix) for c in ['CTRL_neutral_noLoRA','CAL_main_CN_off','CAL_main_CN_off_noLoRA','main']]
rng=np.random.default_rng(1)
def bci(v):
    v=np.asarray(v); return np.percentile([v[rng.integers(0,len(v),len(v))].mean() for _ in range(5000)],[2.5,97.5])
out={}
for nm,a,b in [('CNon_LoRA_vs_ctrl',cal,ct),('CNoff_LoRA_vs_CNoff_noLoRA',off,offn),('CNon_vs_CNoff_LoRA',cal,off),('archived_vs_CNon',mn,cal)]:
    x=a.dPPS-b.dPPS; y=a.SFI-b.SFI
    out[nm]=dict(dPPS_diff=x.mean(),ci=bci(x).tolist(),pct_pos=(x>0).mean()*100,wil_p=stats.wilcoxon(x).pvalue,SFI_diff=y.mean(),SFI_ci=bci(y).tolist())
for nm,a in [('ctrl',ct),('CNon',cal),('CNoff',off),('CNoff_noLoRA',offn),('archived_main',mn)]:
    out['level_'+nm]=dict(dPPS=a.dPPS.mean(),dPPS_ci=bci(a.dPPS).tolist(),SFI=a.SFI.mean(),pos=(a.dPPS>0).mean()*100)
json.dump(out,open(_os.path.join(DER,'calibration_summary.json'),'w'),indent=1,default=float)
print(json.dumps(out,indent=1,default=float))
ref=pd.read_csv(_os.path.join(DER,'onestep_1754_with_states_dedup.csv')).set_index('image')
print(ref.reindex([i+'.jpg' for i in ix]).state.value_counts())
