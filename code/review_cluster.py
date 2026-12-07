"""Comment 12: dependent series (same subject/recording). Null data: each subject has its own AR(1) coefficient; class is constant within subject
and unrelated to dynamics. Compare label permutation across series (what we use) with label permutation across subjects."""
import numpy as np, pandas as pd
import ordinfo as oi, synthetic as sy
K=24; rows=[]
def mi(codes, yi, nc): return oi.mutual_information(oi.joint_counts(yi, codes, nc, K), "mm")
for n_sub, per in [(5, 10), (10, 10), (20, 5)]:
    fp_series=[]; fp_subj=[]; sc=[]
    for r in range(300):
        rng=np.random.default_rng([77,n_sub,r]); S=2*n_sub
        phis=rng.uniform(-0.8,0.8,S); X=np.vstack([sy._ar1(p,per,128,rng) for p in phis])
        sub=np.repeat(np.arange(S),per); ysub=np.array([0]*n_sub+[1]*n_sub); y=ysub[sub]
        X=oi.break_ties_random(X,seed=r); codes=oi.ordinal_codes(X,4,1)
        real=mi(codes,y,2); ps=[];pj=[]
        for _ in range(99):
            ps.append(mi(codes,rng.permutation(y),2)); pj.append(mi(codes,rng.permutation(ysub)[sub],2))
        fp_series.append((1+np.sum(np.array(ps)>=real))/100<=0.05); fp_subj.append((1+np.sum(np.array(pj)>=real))/100<=0.05); sc.append(real)
    rows.append(dict(subjects_per_class=n_sub,series_per_subject=per,fpr_series_permutation=np.mean(fp_series),fpr_subject_permutation=np.mean(fp_subj),mean_I_real=np.mean(sc)))
d=pd.DataFrame(rows); print(d.round(3).to_string(index=False)); d.to_csv("results/review_cluster.csv",index=False)
