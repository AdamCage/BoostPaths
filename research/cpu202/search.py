"""A deterministic stream of library configurations, stepped by a CPU ledger."""
import time
from functools import lru_cache

from research.seal201 import run as seal
from research.native196 import run as native
from boostpaths.pathcontrast import path_weights
import numpy as np
import pandas as pd

bench = seal.old.old.old.bench
source = seal.source
MAX_TRIALS = 512


def proposal(name,n,seed,i,available):
    """Prefix equals the six controls in 194. Slot six tries the native counterpart."""
    if name not in seal.LIBS or not 0<=i<MAX_TRIALS:
        raise ValueError("Unknown configuration")
    initial = bench.configs(name,n,seed)
    if i<6 or i==6 and available:
        p = dict(initial[i if i<6 else 0])
        if name=="catboost":
            p["leaf_estimation_iterations"] = 10
        return p,bool(i>=6)
    rng = np.random.default_rng([seed,202,i,seal.LIBS.index(name)])
    raw = bool(available and rng.random()<.5)
    eta = float(np.exp(rng.uniform(np.log(.025),np.log(.2))))
    depth = int(rng.integers(3,10))
    reg = float(np.exp(rng.uniform(np.log(.25),np.log(32.))))
    frac = float(rng.choice([.6,.8,1.]))
    row = float(rng.choice([.65,.85,1.]))
    min_leaf = int(rng.choice([5,10,20,40,80]))
    s = int(rng.integers(1,2**30))
    p = dict(initial[0],learning_rate=eta)
    if name=="catboost":
        p.update(depth=depth,l2_leaf_reg=reg,rsm=frac,random_seed=s,
                 bootstrap_type="Bernoulli",subsample=row,random_strength=float(rng.choice([0.,.5,1.,2.])),
                 leaf_estimation_iterations=10)
    elif name=="lightgbm":
        p.update(num_leaves=2**(depth-2)-1 if depth>4 else 5,lambda_l2=reg,feature_fraction=frac,
                 bagging_fraction=row,bagging_freq=1,min_data_in_leaf=min_leaf,seed=s)
    else:
        p.update(max_depth=depth,reg_lambda=reg,colsample_bytree=frac,min_child_weight=min_leaf/5.,
                 subsample=row,seed=s)
    return p,raw


class Encoding:
    """Preserve the original one-hot vocabulary across train, validation and prediction."""
    def __init__(self,x,groups):
        self.blocks = native.block_map(x,groups)
        self.widths = [len(z)+1 for z in self.blocks]
        self.cats = native.encode(x[:1],self.blocks)[1] if self.blocks else []

    def frame(self,x,name):
        if not self.cats:
            raise ValueError("No native fields")
        z,cats = native.encode(x,self.blocks)
        if cats!=self.cats:
            raise ValueError("Changed column map")
        d = native.frame(z,cats)
        if name!="catboost":
            for j,width in zip(cats,self.widths,strict=True):
                d[str(j)] = pd.Categorical.from_codes(z[:,j].astype(np.int32),categories=range(width))
        return d


def train(name,p,x,y,rounds,valid,native_cols):
    if name=="catboost" and native_cols:
        p = dict(p,cat_features=native_cols)
    if name=="xgboost" and native_cols:
        xgb = bench.baselines.xgb
        data = xgb.DMatrix(x,label=y,nthread=1,enable_categorical=True)
        if valid is None:
            return xgb.train(p,data,num_boost_round=rounds,verbose_eval=False),None
        history = {}
        check = xgb.DMatrix(valid[0],label=valid[1],nthread=1,enable_categorical=True)
        m = xgb.train(p,data,num_boost_round=rounds,verbose_eval=False,evals=[(check,"validation")],
                      evals_result=history,early_stopping_rounds=50)
        return m,history["validation"]["logloss"]
    model,curve = bench.baselines._train(name,p,x,y,rounds,valid)
    if name=="catboost":
        actual = model.get_all_params()
        if actual["leaf_estimation_iterations"]!=10 or actual["leaf_estimation_method"]!="Newton":
            raise ValueError("Unexpected leaf configuration")
    return model,curve


class Ensemble:
    def __init__(self,name,encoder,models,weights):
        self.name,self.encoder,self.models,self.weights = name,encoder,models,weights

    def decision_function(self,x):
        raw = np.zeros(len(x),dtype=np.float64)
        frame = None
        for w,(m,native_mode) in zip(self.weights,self.models,strict=True):
            if native_mode and frame is None:
                frame = self.encoder.frame(x,self.name)
            z = frame if native_mode else x
            if self.name=="catboost":
                value = m.predict(z,prediction_type="RawFormulaVal",thread_count=1)
            elif self.name=="lightgbm":
                value = m.predict(z,raw_score=True,num_threads=1)
            else:
                value = m.inplace_predict(z,predict_type="margin")
            raw += w*np.asarray(value,dtype=np.float64)
        return raw


def best_six(trials):
    """Preserve trial order within the chosen subset, including all six in the prefix."""
    return sorted(sorted(range(len(trials)),key=lambda i:trials[i]["loss"])[:6])


def budget(entries,indices):
    return sum(e["search_ns"] for e in entries)+sum(entries[i]["refit_ns"] for i in indices)


def search(name,seed,reduced,cap,target_ns,replay=None):
    """Choose six paths. On replay follow the recorded length and ignore clock variation."""
    x,y,_,_,tr,val,groups = reduced
    start = time.process_time_ns()
    encoder = Encoding(x[tr],groups)
    native_ok = bool(encoder.cats)
    floor = 6+int(native_ok)
    if not (0<target_ns and (replay is None or floor<=replay<=MAX_TRIALS)):
        raise ValueError("Invalid policy")
    slack = max(.0005,1.5/len(val))
    plain = x[tr],x[val],x
    expanded = None
    trials,clocks,active = [],[],{}
    curves = []
    total_search = 0

    def snapshot(chosen):
        loss = [trials[j]["loss"] for j in chosen]
        weights = seal.old.suite.entropy_weights(loss,slack)
        ensemble = Ensemble(name,encoder,tuple(active[j] for j in chosen),weights)
        info = dict(rounds=[trials[j]["rounds"] for j in chosen],weights=weights.tolist(),
                    curves_hash=source.digest(*(curves[j] for j in chosen)),
                    evaluated=[trials[j]["evaluated"] for j in chosen],
                    path_losses=loss,indices=chosen,slack=slack,
                    stages=["search"]*6+["refit"]*6 if name=="catboost" else [])
        return ensemble,info

    for i in range(MAX_TRIALS):
        p,encoded = proposal(name,len(tr),seed,i,native_ok)
        if encoded and expanded is None:
            d = encoder.frame(x,name)
            expanded = d.iloc[tr],d.iloc[val],d
        a,b,full = expanded if encoded else plain
        cats = encoder.cats if encoded else []
        train_y,valid = y[tr],(b,y[val])
        before = time.process_time_ns()
        model,curve = train(name,p,a,train_y,cap,valid,cats)
        elapsed = time.process_time_ns()-before
        del model
        curve = np.asarray(curve,dtype=float)
        curves.append(curve)
        n = int(path_weights([curve],len(val))[0][0])
        trials.append(dict(params=p,native=encoded,loss=float(curve[n-1]),rounds=n,
                           evaluated=len(curve),curve=source.digest(curve)))
        total_search += elapsed
        selected = best_six(trials)
        refit = 0
        if i in selected:
            before = time.process_time_ns()
            fitted,_ = train(name,p,full,y,n,None,cats)
            refit = time.process_time_ns()-before
            active[i] = fitted,encoded
            active = {j:active[j] for j in selected}
        clocks.append(dict(search_ns=elapsed,refit_ns=refit))
        cost = total_search+sum(clocks[j]["refit_ns"] for j in selected)
        if i==5:
            fixed = snapshot(selected)
            fixed_cpu = time.process_time_ns()-start
        if replay is not None:
            if i+1==replay:
                break
        elif i+1>=floor and cost>=target_ns:
            break
    tuned = snapshot(selected)
    clocks_total = time.process_time_ns()-start
    return (fixed,tuned,dict(trials=trials,blocks=encoder.blocks),
            dict(cost_ns=cost,full_ns=clocks_total,fixed_ns=fixed_cpu,clock=clocks))


@lru_cache(maxsize=1)
def warm():
    """Warm the same kernels once per worker before recording times."""
    x = np.random.default_rng(202).normal(size=(300,7))
    x[:,0] = (x[:,0]>0).astype(float)
    x[:,1] = 1.-x[:,0]
    groups = np.r_[0,np.arange(6)]
    y = np.arange(len(x))%2
    for name in seal.LIBS:
        seal.old.warm(name)
        enc = Encoding(x,groups)
        d = enc.frame(x,name)
        params,_ = proposal(name,240,202,6,True)
        train(name,params,d.iloc[:240],y[:240],3,(d.iloc[240:],y[240:]),enc.cats)
    m = seal.candidate(202,3).fit(x,y,groups=groups)
    m.decision_function(x[:5])
    m.explain(x[:5],groups=groups)
