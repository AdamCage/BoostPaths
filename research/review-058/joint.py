"""Task-level sensitivity for the absolute 0.01 loss margin and trajectory endpoints."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from power import required

D = Path(__file__).parent
tr = pd.read_csv(D/"trajectory_real.csv")
rep = pd.read_csv(D/"retrain.csv")
assert len(rep) == 42*28*10 and len(tr) == 42*8*9
assert rep.n.min() > 0
key = ["task","method"]
df = tr.groupby(key).mean(numeric_only=True).join(rep.groupby(key).mean(numeric_only=True))
rows = []
measures = ["test_ll", "train_rough", "w1_rough", "train_cancel", "w1_cancel",
            "train_rough16", "w1_rough16", "train_cancel16", "w1_cancel16",
            "logit_mae", "logit_final", "logit_bend", "prob_mae", "prob_bend"]
for a,b in [("path","lgb"), ("path","zero"), ("path","cat_default"), ("extra","cat_default"),
            ("cat_pre750","cat_default"), ("cat_auto250","cat_default"), ("cat_random","cat_default"),
            ("path","cat_pre750")]:
    delta = (df.xs(a,level=1)-df.xs(b,level=1))[measures]
    assert len(delta)==42 and delta.notna().all().all()
    ll = delta.test_ll
    initial = (ll <= .01) & (delta.train_rough < 0) & (delta.w1_rough < 0)
    full = initial & (delta.logit_bend < 0)
    print(a,b,"ll ok, joint H/W, also refit, also H16/W16", (ll<=.01).sum(), initial.sum(),
          full.sum(), (full & (delta.train_rough16 < 0) & (delta.w1_rough16 < 0)).sum(),
          "SD", ll.std(), "K", required(ll.std(), .01))
    for k in measures:
        d=delta[k]
        bound = t.ppf(.975,41)*d.std()/np.sqrt(42)
        rows.append(dict(a=a,b=b,measure=k,mean=d.mean(),low=d.mean()-bound,high=d.mean()+bound,
                         negative=(d<0).sum(),sd=d.std(),joint=full.sum()))
        if k in ("test_ll", "logit_bend", "prob_mae"):
            print(k, *(round(x,7) for x in (d.mean(),d.mean()-bound,d.mean()+bound)),(d<0).sum())
pd.DataFrame(rows).to_csv(D/"joint.csv", index=False, lineterminator="\n")
