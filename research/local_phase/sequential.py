"""Separate exploratory prefix-only test, using new training histories."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from assessment import (GRID,TASKS,draw,panel,SERIES,conditional,weight,allocation,save)
from report import stat
from measure import pair_shape,geometry,decompose
from boostpaths.local_phase import LocalPhaseBoost
from boostpaths.sequential_phase import SequentialPhaseBoost

SERIES["prefix"] = 60104
R = 64
MODES = ("sequential","local","global","cv")


def simulate(job):
    k,world,r0 = job
    te = panel("prefix",k,world)
    records = []
    for r in (r0,r0+1):
        x,y,seed = draw("prefix",k,world,r,128)
        n = len(y)
        w = weight(y,k)
        full = LocalPhaseBoost(k=k,seed=seed).fit(x,y)
        sequential = SequentialPhaseBoost(k=k,seed=seed).fit(x,y)
        assert full.global_transition_==sequential.global_transition_
        train = full.paths(None,("local","global","cv"))
        test = full.paths(te.x,("local","global","cv","plain"))
        train["sequential"],tr_tau = sequential.path_and_transition()
        test["sequential"],tau = sequential.path_and_transition(te.x)
        pilot = test.pop("plain")
        np.testing.assert_array_equal(tau,sequential.detector_.times(test["sequential"]))
        on_plain = sequential.detector_.times(pilot)
        risk = conditional(pilot[GRID],te)*w
        cost,random = allocation(risk,on_plain)
        detail = dict(tau=tau.mean(),sd=tau.std(),zero=np.mean(tau==0),full=np.mean(tau==65),
                      varied=int(tau.min()!=tau.max()),train_tau=tr_tau.mean(),
                      change=np.mean(tau!=on_plain),hard_adv=cost.mean()-random,
                      hard_loss=cost.mean(),common=full.global_transition_,
                      tau_offline=full.rule_.times(pilot).mean())
        current = {}
        for mode in MODES:
            z = test[mode]
            stats = geometry(np.concatenate((train[mode],z),axis=1),n,33,65)
            raw = conditional(z[-1],te).mean()
            row = dict(k=k,world=world,r=r,mode=mode,weight=w,risk=w*raw,raw=raw,**detail,
                       **{a:stats[a] for a in ("H","W","S","H4","W4","zero_train")})
            current[mode] = row
            records.append((row,z[-1].copy()))
        if r==r0:
            previous = {m:test[m][33::2].copy() for m in MODES}
            prev_y = y
            prev_tau = tau
            prev_rows = current
        else:
            scale = np.std(np.r_[prev_y,y],ddof=1) if k==1 else 1.
            for m in MODES:
                d,end = pair_shape(previous[m],test[m][33::2],1./scale)
                pair = dict(D=d,end=end,tau_difference=np.abs(tau-prev_tau).mean())
                current[m].update(pair)
                prev_rows[m].update(pair)
    return records


def main():
    all_data,results = [],[]
    with ProcessPoolExecutor(max_workers=10) as pool:
        for k,world in product(TASKS,("additive","contrast")):
            te = panel("prefix",k,world)
            rows = [pair for chunk in pool.map(simulate,[(k,world,i) for i in range(0,R,2)]) for pair in chunk]
            arms = {}
            for m in MODES:
                arm = [(r,z) for r,z in rows if r["mode"]==m]
                d = pd.DataFrame([r for r,z in arm])
                d["B"],d["V"] = decompose(np.stack([z for r,z in arm]),te,d.weight.to_numpy(),d.raw.to_numpy())
                assert np.array_equal(d.r,np.arange(R))
                arms[m] = d
                all_data.append(d)
            for name in MODES[1:]:
                for field in ("risk","V","H","W","D","H4","S","end"):
                    if name=="cv" and field not in ("risk","V","end"):
                        continue
                    a,b = arms["sequential"][field],arms[name][field]
                    results.append(dict(k=k,world=world,b=name,measure=field,A=a.mean(),B=b.mean(),
                                        **stat(a-b,.01 if field=="risk" else 0.)))
            print(k,world,"OK",flush=True)
    data = pd.concat(all_data,ignore_index=True)
    save(data,"sequential_draws.csv.gz")
    save(data.groupby(["k","world","mode"],as_index=False).mean(numeric_only=True),"sequential_means.csv")
    save(pd.DataFrame(results),"sequential_effects.csv")


if __name__=="__main__":
    main()
