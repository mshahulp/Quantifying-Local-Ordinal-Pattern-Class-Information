"""Comment 53: does the Augmented score reduction follow linear dilution? Synthetic known-answer datasets, same make_aug as UCR Augmented."""
import numpy as np, pandas as pd
import synthetic as sy, ucr_aug, ordinfo as oi
rows=[]
for name in ["ar_pos_neg","sine_freq","trend_easy","sawtooth"]:
    for tau in (1,4):
        for rep in range(20):
            rng=np.random.default_rng([5,rep]); X,y=sy.GENERATORS[name](50,128,rng)
            X=oi.break_ties_random(X,seed=rep)
            Xa=ucr_aug.make_aug(X,rng,normalize=True)
            Xa=oi.break_ties_random(Xa,seed=rep)
            Xn=(X-X.mean(1,keepdims=True))/X.std(1,keepdims=True)
            a=oi.order_information(Xn,y,4,tau,n_surr=10,seed=rep)["score"]["mm"]; b=oi.order_information(Xa,y,4,tau,n_surr=10,seed=rep)["score"]["mm"]
            rows.append(dict(gen=name,tau=tau,orig=a,aug=b))
d=pd.DataFrame(rows).groupby(["gen","tau"]).mean(); d["ratio"]=d.aug/d.orig
print(d.round(4)); print("linear dilution bound L/(L+p) = %.3f"%(128/(128+25)))
d.to_csv("results/review_dilution.csv")
