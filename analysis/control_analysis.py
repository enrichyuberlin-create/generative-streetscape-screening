import os as _os
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
IN = _os.path.join(REPO, "data", "input"); DER = _os.path.join(REPO, "data", "derived")
import json, numpy as np, pandas as pd
from scipy import stats
rng=np.random.default_rng(20261126)
S=json.load(open(_os.path.join(DER,'R1_statistics_summary_dedup.json')))['pps_model']
COEF=S['coefficients']; IC=S['intercept']; F=list(COEF)
P99={'HWR':2.230711,'RWW':29.321181}
d=pd.read_csv(_os.path.join(IN,'control_metrics.csv'))
def pps(x,suf):
    s=IC
    for f in F:
        v=x[f+suf]
        if f in P99: v=np.log1p(v.clip(0,P99[f]))
        s=s+COEF[f]*v
    return s
d['PPS_b']=pps(d,'_before'); d['PPS_a']=pps(d,'_after'); d['dPPS']=d.PPS_a-d.PPS_b
d['id']=d.image.astype(str).str.replace('.jpg','',regex=False)
ref=pd.read_csv(_os.path.join(DER,'onestep_1754_with_states_dedup.csv')); ref['id']=ref.image.str.replace('.jpg','',regex=False)
R={}
# sanity: re-segmented main vs archived
mm=d[d.condition=='main'].merge(ref[['id','proxy_score_before','delta_proxy_score','SFI','Cluster','state','point']],on='id',suffixes=('','_arch'))
R['main_reseg_vs_archived']=dict(n=len(mm),r_PPSbefore=stats.pearsonr(mm.PPS_b,mm.proxy_score_before)[0],
  r_dPPS=stats.pearsonr(mm.dPPS,mm.delta_proxy_score)[0],r_SFI=stats.pearsonr(mm.SFI,mm.SFI_arch)[0],
  mean_dPPS_reseg=mm.dPPS.mean(),mean_dPPS_arch=mm.delta_proxy_score.mean(),median_SFI_reseg=mm.SFI.median(),median_SFI_arch=mm.SFI_arch.median())
# paired main vs control
c=d[d.condition=='CTRL_neutral_noLoRA'][['id','dPPS','SFI','PPS_b','PPS_a']+[f+'_after' for f in F]+['IoU_road','IoU_building','IoU_vegetation','IoU_sky']]
p=mm.merge(c,on='id',suffixes=('_main','_ctrl'))
p['diff']=p.dPPS_main-p.dPPS_ctrl; p['dSFI']=p.SFI_main-p.SFI_ctrl
pts=p.point.unique(); ib={q:np.where(p.point.values==q)[0] for q in pts}
def boot(fun,B=5000):
    o=[]
    for _ in range(B):
        s=rng.choice(pts,len(pts)); ii=np.concatenate([ib[q] for q in s]); o.append(fun(p.iloc[ii]))
    return np.percentile(np.array(o),[2.5,97.5],axis=0).T.tolist()
def h(x): return [x.dPPS_main.mean(),x.dPPS_ctrl.mean(),x['diff'].mean(),(x.dPPS_ctrl>0).mean()*100,(x.dPPS_main>0).mean()*100,(x['diff']>0).mean()*100,
                  x.SFI_main.median(),x.SFI_ctrl.median(),x.dSFI.mean(),x.dPPS_ctrl.median(),x.dPPS_main.median(),
                  stats.spearmanr(x.dPPS_ctrl,x.SFI_ctrl)[0],stats.spearmanr(x.dPPS_main,x.SFI_main)[0]]
nm=['mean_dPPS_main','mean_dPPS_ctrl','mean_diff','pct_pos_ctrl','pct_pos_main','pct_main_gt_ctrl','median_SFI_main','median_SFI_ctrl','mean_dSFI_main_minus_ctrl','median_dPPS_ctrl','median_dPPS_main','rho_ctrl','rho_main']
est=h(p); cis=boot(h)
R['paired']={k:dict(est=e,ci=c_) for k,e,c_ in zip(nm,est,cis)}; R['paired']['n']=len(p)
R['wilcoxon_diff_p']=float(stats.wilcoxon(p['diff']).pvalue)
# decomposition for control & main
dec={}
for lab,suf in [('main','_main'),('ctrl','_ctrl')]:
    pass
# indicator mean changes per condition
ind={}
for cond in ['main','CTRL_neutral_noLoRA','CAL_main_CN_on','CAL_main_CN_off','CAL_main_CN_off_noLoRA']:
    x=d[d.condition==cond]; row={}
    for f in F:
        b=x[f+'_before'];a=x[f+'_after']
        if f in P99: b=np.log1p(b.clip(0,P99[f])); a=np.log1p(a.clip(0,P99[f]))
        row['d'+f]=(a-b).mean(); row['contrib_'+f]=COEF[f]*(a-b).mean()
    row.update(n=len(x),mean_dPPS=x.dPPS.mean(),median_dPPS=x.dPPS.median(),pct_pos=(x.dPPS>0).mean()*100,SFI_mean=x.SFI.mean(),SFI_median=x.SFI.median(),
               IoU_road=x.IoU_road.mean(),IoU_building=x.IoU_building.mean(),IoU_veg=x.IoU_vegetation.mean(),IoU_sky=x.IoU_sky.mean())
    ind[cond]=row
T=pd.DataFrame(ind).T
# by cluster
cl={0:'High-enclosure medium-road',1:'High-green open',2:'Traffic-facility intensified',3:'Wide open arterial'}
bc=p.groupby('Cluster').agg(n=('id','size'),dPPS_main=('dPPS_main','mean'),dPPS_ctrl=('dPPS_ctrl','mean'),diff=('diff','mean'),SFI_main=('SFI_main','mean'),SFI_ctrl=('SFI_ctrl','mean'))
bc.index=[cl[i] for i in bc.index]
# by state
bs=p.groupby('state').agg(n=('id','size'),dPPS_main=('dPPS_main','mean'),dPPS_ctrl=('dPPS_ctrl','mean'),diff=('diff','mean'),SFI_main=('SFI_main','mean'),SFI_ctrl=('SFI_ctrl','mean'))
# calibration: paired within 40
cal=d[d.condition.str.startswith('CAL')].pivot(index='id',columns='condition',values=['dPPS','SFI'])
calm=d[d.condition=='main'].set_index('id').reindex(cal.index)
R['calibration']={}
for cond in ['CAL_main_CN_on','CAL_main_CN_off','CAL_main_CN_off_noLoRA']:
    R['calibration'][cond]=dict(mean_dPPS=cal['dPPS'][cond].mean(),mean_SFI=cal['SFI'][cond].mean(),
       r_dPPS_with_main=stats.pearsonr(cal['dPPS'][cond],calm.dPPS)[0],r_SFI_with_main=stats.pearsonr(cal['SFI'][cond],calm.SFI)[0],
       mean_abs_SFI_diff_vs_main=(cal['SFI'][cond]-calm.SFI).abs().mean(),mean_dPPS_main_same40=calm.dPPS.mean(),mean_SFI_main_same40=calm.SFI.mean())
R['calibration']['wilcoxon_SFI_on_vs_off']=float(stats.wilcoxon(cal['SFI']['CAL_main_CN_on'],cal['SFI']['CAL_main_CN_off']).pvalue)
R['calibration']['wilcoxon_dPPS_off_vs_offnoLoRA']=float(stats.wilcoxon(cal['dPPS']['CAL_main_CN_off'],cal['dPPS']['CAL_main_CN_off_noLoRA']).pvalue)
R['calibration']['wilcoxon_SFI_off_vs_offnoLoRA']=float(stats.wilcoxon(cal['SFI']['CAL_main_CN_off'],cal['SFI']['CAL_main_CN_off_noLoRA']).pvalue)
json.dump(R,open(_os.path.join(DER,'control_summary.json'),'w'),indent=1,default=float)
with pd.ExcelWriter(_os.path.join(DER,'control_analysis.xlsx')) as w:
    T.to_excel(w,'by_condition'); bc.to_excel(w,'paired_by_cluster'); bs.to_excel(w,'paired_by_state')
    p.to_excel(w,'paired_per_image',index=False)
print(json.dumps(R,indent=1,default=float)); print(T.round(3).T.to_string()); print(bc.round(3)); print(bs.round(3))
