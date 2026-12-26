"""Factor the fixed trained tree sequence and the gate used to read it at test time."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from assessment import panel, draw, weight, conditional, save, TASKS, WORLDS
from boostpaths.local_phase import LocalPhaseBoost, _path, _post
from report import stat, read


def run(key):
    k,world,r0 = key
    te = panel("main",k,world)
    data = []
    for r in range(r0,r0+4):
        x,y,seed = draw("main",k,world,r,128)
        model = LocalPhaseBoost(k=k,seed=seed).fit(x,y)
        local = model.transition(te.x)
        glob = np.full(len(te.x),model.global_transition_)
        oof = model.train_transition_
        seen = model.transition(x)
        row = dict(k=k,world=world,r=r,tau_train=oof.mean(),tau_seen=seen.mean(),
                   tau_new=local.mean(),train_inference_gap=np.mean(abs(oof-seen)),
                   same_time=np.mean(oof==seen),cv=model.global_transition_)
        for name in ("global","local","matched","plain"):
            trees = model.pilot_ if name=="plain" else model.trees_[name]
            raw = _path(te.x,trees,k,model.initial_)
            for gate,tau in (("l",local),("g",glob)):
                anchor = raw[tau,np.arange(len(local))]
                z = anchor+model.shrink*(raw[-1]-anchor)
                row[name+"_"+gate] = weight(y,k)*conditional(z,te).mean()
        a,b,c,d = [row[name] for name in ("global_g","global_l","local_g","local_l")]
        row.update(learning=((c-a)+(d-b))/2,reading=((b-a)+(d-c))/2,interaction=(d-c)-(b-a),
                   total=d-a,training_g=c-a,reading_g=b-a,training_l=d-b,reading_l=d-c,
                   matched=row["matched_g"]-a,conditional=d-row["matched_g"],
                   post=row["plain_l"]-row["plain_g"])
        data.append(row)
    return data


def main():
    with ProcessPoolExecutor(max_workers=11) as pool:
        out = pool.map(run,product(TASKS,WORLDS,range(0,48,4)))
        frame = pd.DataFrame([row for result in out for row in result])
    keys = ["k","world","r"]
    original = read("main","methods").pivot(index=keys,columns="mode",values="risk")
    for mode,c in (("local","local_l"),("global","global_g"),("matched","matched_g"),
                   ("post","plain_l"),("post_global","plain_g")):
        actual = frame.set_index(keys)[c]
        np.testing.assert_allclose(actual,original.loc[actual.index,mode],atol=1e-10,rtol=0.)
    np.testing.assert_allclose(frame.learning+frame.reading,frame.total,atol=1e-14)
    summary = []
    for (k,w),df in frame.groupby(["k","world"]):
        for name in ("learning","reading","interaction","total","training_g","training_l",
                     "reading_g","reading_l","matched","conditional","post","train_inference_gap"):
            summary.append(dict(k=k,world=w,measure=name,**stat(df[name])))
    save(frame,"swap_draws.csv.gz")
    save(pd.DataFrame(summary),"swap_contrasts.csv")
    save(frame.groupby(["k","world"],as_index=False).mean(numeric_only=True),"swap_means.csv")
    print("Validated",len(frame)*5,"previous risk values")


if __name__=="__main__":
    main()
