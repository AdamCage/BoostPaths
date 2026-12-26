"""Change only one tree at the same state, keep the parent history intact."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.tree import DecisionTreeRegressor

import laws
from boostpaths.phase_model import fit_path
from run import write_csv
from summarize import stat

laws.SEEDS.update(separation=59060, intervention=59061)
R = 128


def labels(model,x):
    _,idx,inv = np.unique(model.apply(x),return_index=True,return_inverse=True)
    return idx[inv]


def study(key):
    k,world,parent = key
    te = laws.evaluation("intervention",k,world)
    n = 128
    rows = []
    for r in range(R):
        x,y,seed = laws.draw("separation",k,world,n,r)
        full = np.vstack([x,te.x])
        models = {}
        path = fit_path(x,y,te.x,k,parent,seed,observer=lambda t,m:models.update({t:m}))
        target = np.eye(k)[y] if k>1 else y[:,None]
        scale = laws.weight(y,k)
        obs = []
        prev = labels(models[33],x)
        for t in range(34,66):
            curr = labels(models[t],x)
            z = path[t-1,:n]
            w = .08*k*(target-(softmax(z,axis=1) if k>1 else z))
            # Use the actual preceding tree, including its rounding, as in fit_path.
            v = models[t-1].predict(x).reshape(-1,k)
            local = dict(repeat_actual=float(np.array_equal(curr,prev)))
            old = path[t-1,n:]
            base = laws.conditional(old,te).mean()
            for b,suffix in ((0.,"off"),(.4,"on")):
                new = DecisionTreeRegressor(max_depth=2,min_samples_leaf=6,random_state=seed+t)
                new.fit(x,.2*w+b*v)
                parts = labels(new,x)
                alt = old+new.predict(te.x).reshape(-1,k)
                if parent=="late" and b>0:
                    np.testing.assert_array_equal(parts,curr)
                    np.testing.assert_allclose(alt,path[t,n:],rtol=0.,atol=1.e-13)
                local["repeat_"+suffix] = float(np.array_equal(parts,prev))
                local["root_"+suffix] = float(new.tree_.feature[0]==models[t-1].tree_.feature[0])
                local["change_"+suffix] = float(not np.array_equal(curr,parts))
                local["risk_"+suffix] = scale*(laws.conditional(alt,te).mean()-base)
            obs.append(local)
            prev = curr
        row = dict(k=k,world=world,parent=parent,r=r)
        row.update({name:np.mean([o[name] for o in obs]) for name in obs[0]})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    with ProcessPoolExecutor(max_workers=12) as pool:
        frame = pd.concat(pool.map(study,product(laws.TASKS,laws.WORLDS,("late","shrink"))))
    write_csv(frame,"intervention_draws.csv.gz")
    summary = []
    for (k,w,parent),df in frame.groupby(["k","world","parent"]):
        for m in ("repeat","root","risk"):
            on,off = df[m+"_on"],df[m+"_off"]
            summary.append(dict(k=k,world=w,parent=parent,measure=m,on=on.mean(),off=off.mean(),
                                actual_repeat=df.repeat_actual.mean(),changed_off=df.change_off.mean(),
                                **stat(on-off)))
    write_csv(pd.DataFrame(summary),"intervention_effects.csv")


if __name__=="__main__":
    main()
