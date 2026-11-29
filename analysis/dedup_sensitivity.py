# Sensitivity of BT scores, PPS model and one-step results to duplicated response files
import os as _os
REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
IN = _os.path.join(REPO, "data", "input")
import numpy as np, pandas as pd, itertools, json, sys
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
NP=IN; E=IN
OUT=sys.argv[1]; rng=np.random.default_rng(1)
sv=pd.read_excel(f"{E}/survey_judgments_all_returned_sheets.xlsx"); pl=pd.read_csv(f"{E}/pair_list_shuffled.csv"); pl.columns=['imageA','imageB']
key=lambda d:d.imageA+'|'+d.imageB; pos=dict(zip(key(pl),pl.index//200+1)); sv['k']=key(sv); sv['task']=sv.k.map(pos)
sv['sheet']=sv['来源文件']; m=sv['来源文件']=='1-5.csv'; sv.loc[m,'sheet']='1-5.csv#'+(np.arange(m.sum())//200).astype(str)
sheets=sv.groupby('sheet').agg(task=('task',lambda x:x.mode().iat[0]),n=('k','size'))
# identify exact duplicate sheets (identical pairs and winners)
sig={s:tuple(sv[sv.sheet==s].sort_values('k')[['k','winner']].itertuples(index=False,name=None)) for s in sheets.index}
groups={}
for s,g in sig.items(): groups.setdefault(g,[]).append(s)
dup_groups=[sorted(v) for v in groups.values() if len(v)>1]
keep=set(min(v) for v in groups.values())
import os
if os.environ.get('DROP40'): keep-= {'43.csv','44.csv','47.csv'}
R={'n_sheets':len(sheets),'n_rows':len(sv),'exact_duplicate_groups':dup_groups,'n_unique_sheets':len(keep)}
d=sv[sv.sheet.isin(keep)].copy(); R['n_rows_dedup']=len(d); R['distinct_tasks']=int(d.task.nunique())
# near-duplicate check among remaining sheets of the same task
near=[]
for t,gg in sheets[sheets.index.isin(keep)].groupby('task'):
    for a,b in itertools.combinations(gg.index,2):
        A=sv[sv.sheet==a].set_index('k').winner; B=sv[sv.sheet==b].set_index('k').winner; c=A.index.intersection(B.index)
        near.append([int(t),a,b,len(c),float((A[c]==B[c]).mean())])
R['replicate_sheet_agreement']=near
imgs=sorted(set(sv.imageA)|set(sv.imageB)); ix={k:i for i,k in enumerate(imgs)}
def arrays(x):
    A=x.imageA.map(ix).values; B=x.imageB.map(ix).values; W=np.where(x.winner==x.imageA,A,B); L=np.where(x.winner==x.imageA,B,A); return A,B,W,L
def fit_bt(W,L,n,iters=3000):
    w=np.bincount(W,minlength=n).astype(float); p=np.ones(n)
    for _ in range(iters):
        den=np.zeros(n); s=1/(p[W]+p[L]); np.add.at(den,W,s); np.add.at(den,L,s)
        pn=(w+1e-9)/den; pn/=np.exp(np.mean(np.log(pn)))
        if np.max(np.abs(pn-p))<1e-11: p=pn; break
        p=pn
    return np.log(p)
_,_,W0,L0=arrays(sv); th0=fit_bt(W0,L0,len(imgs)); A1,B1,W1,L1=arrays(d); th1=fit_bt(W1,L1,len(imgs))
mod=pd.read_excel(f"{IN}/12_400image_modeling_table_en.xlsx").set_index('image')
slope,icpt=np.polyfit(th0,mod.bt_score_mapped_to_elo.reindex(imgs).values,1); R['mapping_from_logability']=[slope,icpt]
y0=mod.bt_score_mapped_to_elo.reindex(imgs).values; y1=icpt+slope*th1
R['bt_dedup_vs_original']=dict(pearson=float(np.corrcoef(y0,y1)[0,1]),spearman=float(stats.spearmanr(y0,y1)[0]),mean_abs_diff=float(np.abs(y0-y1).mean()))
R['exposures_dedup']=[int(v) for v in np.percentile(np.bincount(np.r_[A1,B1],minlength=len(imgs)),[0,50,100])]
# reliability on de-duplicated data: split-half by sheet; held-out accuracy with sheet-level folds
us=np.array(sorted(keep)); sh=[]
for _ in range(300):
    h=rng.permutation(us)[:len(us)//2]; mk=d.sheet.isin(h).values
    sh.append(stats.spearmanr(fit_bt(W1[mk],L1[mk],len(imgs),800),fit_bt(W1[~mk],L1[~mk],len(imgs),800))[0])
R['split_half_dedup']=[float(np.mean(sh)),*map(float,np.percentile(sh,[2.5,97.5]))]; R['spearman_brown_dedup']=float(2*np.mean(sh)/(1+np.mean(sh)))
fold=dict(zip(us,rng.integers(0,10,len(us)))); fo=d.sheet.map(fold).values; acc=[]
for k in range(10):
    tr=fo!=k; th=fit_bt(W1[tr],L1[tr],len(imgs),1000); acc.append(((th[W1[~tr]]-th[L1[~tr]])>0).mean())
R['heldout_accuracy_sheetfolds_dedup']=float(np.mean(acc))
# model-implied agreement for independent replicate sheets vs observed
for t in [1,2,3]:
    pass
pr=lambda th,a,b:1/(1+np.exp(-(th[a]-th[b])))
rep=[r for r in near if r[4]<0.95]
exp_ag=[]
for t,a,b,n,obs in rep:
    x=sv[sv.sheet==a]; aa=x.imageA.map(ix).values; bb=x.imageB.map(ix).values; p=pr(th1,aa,bb); exp_ag.append([t,a,b,obs,float(np.mean(p**2+(1-p)**2))])
R['replicate_observed_vs_BT_expected_agreement']=exp_ag
# position effect on dedup
lw=int((d.winner==d.imageA).sum()); R['left_win_pct_dedup']=lw/len(d)*100; R['left_binom_p_dedup']=float(stats.binomtest(lw,len(d)).pvalue)
# refit PPS on de-duplicated target with the same grouped 80/20 split
F=['FD','CR','BE','HWR','SVF','GVI','RWW','TFP']; t=mod.reset_index(); t['y1']=t.image.map(dict(zip(imgs,y1)))
tr_ids=pd.read_csv(f"{IN}/grouped_80_20/train_image_ids.csv").iloc[:,0]; te_ids=pd.read_csv(f"{IN}/grouped_80_20/test_image_ids.csv").iloc[:,0]
A=t[t.image.isin(tr_ids)]; T=t[t.image.isin(te_ids)]
res={}
for yc in ['bt_score_mapped_to_elo','y1']:
    lr=LinearRegression().fit(A[F],A[yc]); p=lr.predict(T[F]); yy=T[yc]
    g=t.image.str.split('_').str[0]; cv=[]
    for a,b in GroupKFold(5).split(t,t[yc],g):
        l2=LinearRegression().fit(t.iloc[a][F],t.iloc[a][yc]); q=l2.predict(t.iloc[b][F]); z=t.iloc[b][yc]; cv.append(1-((z-q)**2).sum()/((z-z.mean())**2).sum())
    res[yc]=dict(intercept=lr.intercept_,coef=dict(zip(F,lr.coef_)),holdout_R2=1-((yy-p)**2).sum()/((yy-yy.mean())**2).sum(),holdout_MAE=float(np.abs(yy-p).mean()),
                 holdout_RMSE=float(np.sqrt(((yy-p)**2).mean())),holdout_spearman=float(stats.spearmanr(yy,p)[0]),cv5_R2=float(np.mean(cv)),model=lr)
R['pps_refit']={k:{kk:vv for kk,vv in v.items() if kk!='model'} for k,v in res.items()}
# apply refit PPS to the 1754 one-step pairs
mm=pd.read_excel(f"{IN}/1754_final_merged_score_table.xlsx")
def score(lr,suf): X=mm[[f+suf for f in F]]; X.columns=F; return lr.predict(X)
d_old=mm.delta_proxy_score.values; d_new=score(res['y1']['model'],'_after')-score(res['y1']['model'],'_before')
md0,ms=np.median(d_old),mm.SFI.median(); md1=np.median(d_new)
st=lambda dd,md:np.where(dd>=md,np.where(mm.SFI>=ms,'HH','HL'),np.where(mm.SFI>=ms,'LH','LL'))
R['onestep_with_dedup_PPS']=dict(mean=float(d_new.mean()),median=float(md1),positive_pct=float((d_new>0).mean()*100),
    spearman_with_original_dPPS=float(stats.spearmanr(d_old,d_new)[0]),pearson_dPPS_SFI=float(stats.pearsonr(d_new,mm.SFI)[0]),spearman_dPPS_SFI=float(stats.spearmanr(d_new,mm.SFI)[0]),
    same_state_pct=float((st(d_old,md0)==st(d_new,md1)).mean()*100))
def conv(o):
    if isinstance(o,(np.floating,np.integer)): return o.item()
    if isinstance(o,np.ndarray): return o.tolist()
    return str(o)
json.dump(R,open(f"{OUT}/survey_dedup_sensitivity{os.environ.get('DROP40','')}.json","w"),indent=1,ensure_ascii=False,default=conv)
print(json.dumps(R,indent=1,ensure_ascii=False,default=conv))
