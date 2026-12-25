"""054. Paired 128-label experiments on the two known development panels."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import holdout_data, random_sources
from .penalty_engines import HISTORY

PLAN = Path("experiments/054.json")
CONFIG = json.loads(PLAN.read_bytes())
NAMES = holdout_data.TASKS + random_sources.TASKS
MODULES = {28: holdout_data, 33: random_sources}
STEPS = CONFIG["steps"]
RANDOM = CONFIG["random"]
METHODS = CONFIG["engines"] + CONFIG["defaults"] + ["logit", "constant"]
SOURCES = [PLAN, Path(__file__), Path("research/protocols/054.md"),
           Path("src/boostpaths/penalty_engines.py"), Path("native/lightgbm-4.7.0.patch"),
           Path("env/regularization/uv.lock"), *(Path(m.__file__) for m in MODULES.values())]
EXTRA = {"extra": dict(extra_trees=True), "smooth": dict(path_smooth=10.),
         "bag": dict(bagging_fraction=.75, bagging_freq=1),
         "feature": dict(feature_fraction_bynode=.65)}


def digest(path):
    data = Path(path).read_bytes()
    if Path(path).suffix not in (".dll", ".gz", ".csv", ".png"):
        data = data.replace(b"\r\n", b"\n")
    return sha256(data).hexdigest()


def inputs():
    return {p.resolve().relative_to(Path.cwd()).as_posix(): digest(p) for p in SOURCES}


def environment():
    import lightgbm as lgb
    if getattr(lgb.basic._LIB, "LGBM_BoostPathsABI", lambda: None)() != 1:
        raise RuntimeError("Need the ABI 1 build from 051")
    return dict(python=platform.python_version(), system=platform.system(),
                versions={p:version(p) for p in ("numpy","scipy","lightgbm","xgboost",
                                                  "scikit-learn","catboost")},
                binary=digest(lgb.basic._LIB._name))


def panels():
    records = []
    for panel, module in MODULES.items():
        h = sha256()
        for name in module.TASKS:
            x, y = module.load_task(name)
            h.update(name.encode("ascii") + b"\0")
            h.update(x.astype("<f8").tobytes())
            h.update(y.astype("i1").tobytes())
            records.append((panel, name, x, y))
        if h.hexdigest() != CONFIG["panels"][str(panel)]:
            raise ValueError(f"Data mismatch {panel}")
    if len(set(NAMES)) != 42 or not set(CONFIG["variance_tasks"]) <= set(NAMES):
        raise ValueError("Invalid panels")
    return records


def partition(i, repeat, y):
    seed = CONFIG["split_seed"] + 100*i + repeat
    tr, te = next(StratifiedShuffleSplit(1, train_size=CONFIG["train_n"], random_state=seed)
                  .split(y, y))
    if (np.bincount(y[tr], minlength=2).min()<3 or len(np.unique(y[te]))!=2
            or not np.array_equal(np.sort(np.r_[tr,te]), np.arange(len(y)))):
        raise ValueError(f"Invalid outer split {i}, {repeat}")
    splitter = StratifiedKFold(CONFIG["folds"], shuffle=True, random_state=seed+10000)
    folds = list(splitter.split(y[tr], y[tr]))
    if (not np.array_equal(np.sort(np.concatenate([v for _,v in folds])), np.arange(len(tr)))
            or any(np.intersect1d(a,v).size for a,v in folds)):
        raise ValueError("Invalid inner partition")
    return tr, te, folds


def model_seed(i, repeat, draw, block):
    return CONFIG["model_seed"]+8192*(4*((8*i+repeat)*5+draw)+block)


def loss(y, z):
    return (np.logaddexp(0., z) - y[:,None]*z).mean(axis=0)


def scores(y, z):
    if not np.isfinite(z).all() or z.ndim!=2 or len(z)!=len(y):
        raise ValueError("Invalid test logits")
    return dict(logloss=loss(y,z).tolist(), brier=((expit(z)-y[:,None])**2).mean(axis=0).tolist(),
                auc=[float(roc_auc_score(y, col)) for col in z.T],
                constant=(np.ptp(z,axis=0)==0).astype(int).tolist())


def _default(method, x, y, query, seed):
    if method=="lgb_default":
        from lightgbm import LGBMClassifier
        m=LGBMClassifier(n_jobs=1, random_state=seed, verbosity=-1).fit(x,y)
        raw=m.booster_.predict(query, raw_score=True, num_threads=1)
        n=m.booster_.current_iteration()
    elif method=="xgb_default":
        from xgboost import XGBClassifier
        m=XGBClassifier(n_jobs=1, random_state=seed, verbosity=0).fit(x,y)
        raw=m.predict(query,output_margin=True)
        n=m.get_booster().num_boosted_rounds()
    elif method=="cat_default":
        from catboost import CatBoostClassifier
        m=CatBoostClassifier(random_seed=seed,thread_count=1,verbose=False,
                             allow_writing_files=False).fit(x,y)
        raw=m.predict(query,prediction_type="RawFormulaVal",thread_count=1)
        n=m.tree_count_
    else:
        raise ValueError(method)
    return np.asarray(raw,dtype=float)[:,None], int(n)


def predict(method, x, y, query, seed, steps=STEPS):
    """Fit on x,y only. Return prefix margins and the actual final tree count."""
    if method in CONFIG["defaults"]:
        return _default(method,x,y,query,seed)
    if method=="constant":
        return np.full((len(query),1),logit((y.sum()+.5)/(len(y)+1))), 0
    if method=="logit":
        return np.column_stack([make_pipeline(StandardScaler(),
                    LogisticRegression(C=c,max_iter=5000,tol=1e-9)).fit(x,y).decision_function(query)
                                for c in CONFIG["logit_C"]]), 0
    if method not in CONFIG["engines"]:
        raise ValueError(method)
    if method in ("cat","cat_random"):
        from catboost import CatBoostClassifier
        m=CatBoostClassifier(loss_function="Logloss",boost_from_average=True,learning_rate=.07,
                             iterations=max(steps),grow_policy="SymmetricTree",depth=4,
                             border_count=64,boosting_type="Plain",bootstrap_type="No",
                             random_strength=float(method=="cat_random"),l2_leaf_reg=3.,
                             leaf_estimation_method="Newton",leaf_estimation_iterations=1,
                             random_seed=seed,thread_count=1,verbose=False,
                             allow_writing_files=False).fit(x,y)
        n=m.tree_count_
        raw=[m.predict(query,ntree_end=min(t,n),prediction_type="RawFormulaVal",thread_count=1)
             for t in steps]
    elif method=="xgb":
        import xgboost as xgb
        params=dict(objective="binary:logistic",base_score=float(y.mean()),eta=.07,max_depth=4,
                    tree_method="hist",max_bin=64,min_child_weight=1.,reg_lambda=3.,seed=seed,nthread=1)
        m=xgb.train(params,xgb.DMatrix(x,label=y,nthread=1),num_boost_round=max(steps))
        dm=xgb.DMatrix(query,nthread=1)
        n=m.num_boosted_rounds()
        raw=[m.predict(dm,iteration_range=(0,t),output_margin=True) for t in steps]
    else:
        import lightgbm as lgb
        params=dict(objective="binary",boost_from_average=True,learning_rate=.07,max_depth=4,
                    num_leaves=16,max_bin=64,min_data_in_leaf=10,min_sum_hessian_in_leaf=1.,
                    lambda_l2=3.,seed=seed,num_threads=1,force_col_wise=True,deterministic=True,
                    verbosity=-1,use_missing=False,zero_as_missing=False,is_enable_sparse=False,
                    enable_bundle=False)
        params.update(EXTRA.get(method, {}))
        if method in ("path","zero","shuffle"):
            if getattr(lgb.basic._LIB, "LGBM_BoostPathsABI", lambda: None)()!=1:
                raise RuntimeError("Missing patched LightGBM")
            params.update(trajectory_penalty=.5,
                          trajectory_history=HISTORY["previous" if method=="path" else method])
        m=lgb.train(params,lgb.Dataset(x,label=y),num_boost_round=max(steps),
                    keep_training_booster=True)
        n=m.current_iteration()
        raw=[m.predict(query,raw_score=True,num_iteration=t,num_threads=1) for t in steps]
    return np.column_stack(raw).astype(float), int(n)


def trial(method, x, y, query, eval_y, folds, seed):
    """Cross-fit all choices before evaluating the refitted paths."""
    tuned=method in CONFIG["engines"] or method=="logit"
    cv=[]
    if tuned:
        n=len(CONFIG["logit_C"]) if method=="logit" else len(STEPS)
        out=np.full((len(y),n), np.nan)
        for k,(a,v) in enumerate(folds):
            out[v],_=predict(method,x[a],y[a],x[v],seed+k*8192)
        if not np.isfinite(out).all():
            raise ValueError("Incomplete OOF logits")
        cv=loss(y,out).tolist()
    z,count=predict(method,x,y,query,seed+3*8192)
    return dict(method=method, model_seed=seed+3*8192, tree_count=count, cv=cv, **scores(eval_y,z))


def one(job):
    panel,name,x,y,repeat=job
    i=NAMES.index(name)
    tr,te,folds=partition(i,repeat,y)
    draws=CONFIG["draws"] if name in CONFIG["variance_tasks"] else 1
    out=[]
    for draw in range(draws):
        for method in (RANDOM if draw else METHODS):
            row=trial(method,x[tr],y[tr],x[te],y[te],folds,model_seed(i,repeat,draw,0))
            out.append(dict(panel=panel,task=name,repeat=repeat,draw=draw,
                            train_n=len(tr),label_budget=len(tr),n_positive=int(y[tr].sum()),
                            n_independent_groups=None,n_eval=len(te),
                            train_hash=sha256(tr.astype("<i8").tobytes()).hexdigest(),**row))
    return out


def literal(data):
    return (json.dumps(data,ensure_ascii=False,allow_nan=False,sort_keys=True,
                       separators=(",",":"))+"\n").encode()


def run(folder, jobs):
    # Checkpoint by outer split. Refuse resume after a change of code or binary.
    folder.mkdir(exist_ok=True,parents=True)
    metadata=literal(dict(inputs=inputs(),environment=environment()))
    checkpoint=folder/"run.json"
    if checkpoint.exists():
        if checkpoint.read_bytes()!=metadata:
            raise ValueError("Checkpoint environment mismatch, use a fresh --out")
    else:
        checkpoint.write_bytes(metadata)
    work=[]
    for panel,name,x,y in panels():
        for r in range(CONFIG["repeats"]):
            dest=folder/f"{name}-{r}.json"
            if not dest.exists():
                work.append((dest,(panel,name,x,y,r)))
    print("Pending",len(work),flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures={pool.submit(one,job):dest for dest,job in work}
        for k,fut in enumerate(as_completed(futures),1):
            dest=futures[fut]
            block=literal(fut.result())
            temp=dest.with_suffix(".tmp")
            temp.write_bytes(block)
            temp.replace(dest)
            if k%10==0 or k==len(work):
                print(k, dest.name, flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=4)
    args=parser.parse_args()
    run(args.out,args.jobs)
