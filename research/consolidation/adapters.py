"""Thin interfaces to the frozen estimators. No test roles here."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import numpy as np


class Encoder:
    """One numerical column per input field. Medians and frequency ranks from fit only."""
    def fit(self,X,cats=()):
        X=np.asarray(X,dtype=np.float64)
        if X.ndim!=2 or len(X)==0 or not X.shape[1] or np.isinf(X).any():
            raise ValueError("Invalid design")
        self.width=X.shape[1]
        self.cats=tuple(cats)
        self.maps={}
        self.fill=np.zeros(self.width)
        for j in range(self.width):
            col=X[:,j]
            clean=col[~np.isnan(col)]
            if j in self.cats:
                keys,counts=np.unique(clean,return_counts=True)
                order=np.argsort(-counts,kind="stable")
                ranks=np.empty(len(order),dtype=np.int64)
                ranks[order]=1+np.arange(len(order))
                self.maps[j]=(keys,np.r_[ranks,0])
            elif len(clean)!=len(col) and len(clean):
                self.fill[j]=np.median(clean)
        return self

    def transform(self,X,native=False):
        a=np.array(X,dtype=np.float64,order="C",copy=True)
        if a.ndim!=2 or a.shape[1]!=self.width or np.isinf(a).any():
            raise ValueError("Schema mismatch")
        if not native:
            r,c=np.where(np.isnan(a))
            a[r,c]=self.fill[c]
        for j,(keys,ranks) in self.maps.items():
            col=np.asarray(X)[:,j]
            idx=np.searchsorted(keys,col)
            idx[np.r_[keys,np.nan][idx]!=col]=len(keys)
            a[:,j]=ranks[idx]
        return a


def split_valid(val,seed):
    if "time" in val:
        times=val["time"]
        levels=np.unique(times)
        if len(levels)<2:
            raise ValueError("Two successive validation periods required")
        assign=times>=levels[len(levels)//2]
    else:
        levels,group=np.unique(val["g"],return_inverse=True)
        if len(levels)<2:
            raise ValueError("At least two validation groups required")
        assign=(np.random.default_rng([seed,260,0]).permutation(len(levels))[group.ravel()]%2).astype(bool)
    return ~assign,assign


def forward_family(model,x,y,cats,group,v,z,h,time,policies=("strand","tree")):
    """One forward direction, no exchange of future and past or random target encoding."""
    from boostpaths.crest_paths.basis import compile_path
    from boostpaths.strand_paths.atlas import train
    from boostpaths.strand_paths.trees import basis,calibrate
    from boostpaths.crest_paths.model import clusters
    from threadpoolctl import threadpool_limits

    y,z=np.asarray(y,dtype=float),np.asarray(z,dtype=float)
    g=clusters(x,group)
    early,late=split_valid(dict(time=time),model.random_state)
    if set(h[early]).intersection(h[late]):
        raise ValueError("Validation group in both periods")
    with threadpool_limits(limits=1):
        maps,trace=train(x,y,cats,g,policies)
        models=model._trees(x,y,(),g,v[early],z[early])
        nodes,center,design,report=basis(models,x,v[late])
        mu=center[-1]
        report.update(paths=[dict(kept=m.n_estimators_,curve=m.validation_curve_.tolist())
                             for m in models],stop=int(early.sum()),calibrate=int(late.sum()),fits={})
        family={}
        for k,mapping in maps.items():
            base=mapping.predict(x).mean(0)
            a=mapping.predict(v[late])-base
            b,w,alpha,stats=calibrate(design,a,z[late],mu,h[late])
            shift=float(mu+b-center@w-base@alpha)
            fitted=tuple(compile_path(m,vals,w,shift) for m,vals in zip(models,nodes,strict=True))
            answer=copy(model)
            answer.policy=k
            answer.estimators_=fitted
            answer.n_estimators_=sum(m.n_estimators_ for m in fitted)
            answer.tables_,answer.slopes_=mapping,alpha
            answer.classes_,answer.n_features_in_=np.array([0,1]),x.shape[1]
            answer.validation_fold_=late.astype(int)
            report["fits"][k]=dict(weights=w.tolist(),blocks=alpha.tolist(),b=b,shift=shift,**stats)
            answer.dictionary_,answer.calibration_=trace,(report,)
            np.testing.assert_allclose(answer.decision_function(v[late]),mu+b+design@w+a@alpha,atol=1e-9,rtol=0.)
            family[k]=answer
        return family


# Library-native missing values and categorical handling. Nothing fitted on queries.
RIVALS=("catboost","lightgbm","xgboost")
MIXES={"compact090":("compact_six","CompactBoostSix",{}),
       "geometry110":("geometry","GeometryBoost",{}),
       "paired118":("paired","PairedTableBoost",{}),
       "adaptive131":("adaptive_table","AdaptiveTableBoost",{}),
       "axis131":("adaptive_table","AdaptiveTableBoost",dict(mode="axis")),
       "fork165":("fork_table","ForkTableBoost",{}),
       "aligned198":("aligned_routes","AlignedRouteBoost",{}),
       "off198":("aligned_routes","AlignedRouteBoost",dict(alignment="off")),
       "scale212":("scale_paths","ScalePathBoost",{}),
       "main230":("main_effects","MainEffectBoost",{}),
       "pure231":("lattice_paths","LatticePathBoost",dict(mode="pure")),
       "axis237":("refit_paths","RefitPathBoost",dict(mode="axis")),
       "refit238":("refit_paths","RefitPathBoost",{})}
SINGLE=("flat245","shared249","axis252","common252","cycle252","clip252",
        "axis-local","local-2","local-4","shared-pool")
TABLE=("strand261","tree261","weave262","bare262")
EARLY=("symmetric060","maxbias061","pursuit070","off070")
BASIC=("constant","logistic")
GRID=((8,.05,6.,128,8,1.),(6,.10,3.,128,12,.85),(4,.07,6.,64,10,1.),
      (8,.09,2.,128,8,.85),(6,.12,2.,255,16,.9),(3,.10,1.,64,8,1.))


def native_data(x,method,cats):
    if not cats:
        return x
    import pandas as pd
    df=pd.DataFrame(x,columns=[f"x{i}" for i in range(x.shape[1])])
    for j in cats:
        name=f"x{j}"
        s=df[name].astype("int32")
        # Reserve code zero in the training vocabulary even if the whole query is unseen.
        if method=="xgboost":
            df[name]=pd.Categorical(s,categories=np.arange(int(s.max())+1,dtype=np.int32))
        else:
            df[name]=s if method=="catboost" else s.astype("category")
    return df


def library(name,x,y,v,z,cats,seed,rounds,patience,j):
    d,r,l2,bins,minimum,fraction=GRID[j]
    if j==0:
        d=6 if name!="lightgbm" else -1
    if name=="catboost":
        from catboost import CatBoostClassifier
        params=dict(iterations=rounds,depth=d,learning_rate=r,l2_leaf_reg=l2,
                    border_count=bins,thread_count=1,random_seed=seed,leaf_estimation_iterations=10,
                    allow_writing_files=False,verbose=False,cat_features=list(cats),
                    loss_function="Logloss",one_hot_max_size=2 if j%2==0 else 8)
        if fraction<1:
            params.update(bootstrap_type="Bernoulli",subsample=fraction)
        return CatBoostClassifier(**params).fit(x,y,eval_set=(v,z),use_best_model=True,
                                              early_stopping_rounds=patience)
    if name=="lightgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=rounds,num_leaves=(31,48,15,63,31,7)[j],
            learning_rate=r,reg_lambda=l2,min_child_samples=minimum,max_bin=bins,
            subsample=fraction,subsample_freq=1,max_depth=d,random_state=seed,n_jobs=1,
            verbosity=-1,deterministic=True,force_col_wise=True,max_cat_to_onehot=(4 if j%2 else 8)
            ).fit(x,y,eval_set=[(v,z)],eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(patience,verbose=False)])
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=rounds,learning_rate=r,reg_lambda=l2,
        max_depth=d,min_child_weight=minimum/4,max_bin=bins,subsample=fraction,
        n_jobs=1,random_state=seed,early_stopping_rounds=patience,tree_method="hist",
        enable_categorical=True,max_cat_to_onehot=(4 if j%2 else 8),
        eval_metric="logloss").fit(x,y,eval_set=[(v,z)],verbose=False)


def fit_original(name,x,y,v,z,cats,g,h,time,seed,rounds,patience,j=0):
    """Call a historical estimator on explicitly prepared inputs."""
    from importlib import import_module
    if name in BASIC:
        if name=="constant":
            return float(np.log((y.sum()+.5)/(len(y)-y.sum()+.5)))
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        return make_pipeline(StandardScaler(),LogisticRegression(C=(1,.1,10,.01,100,.001)[j],
                          max_iter=500,random_state=seed)).fit(x,y)
    if name in EARLY:
        from boostpaths.maxbias import MaxBiasBoost
        from boostpaths.symmetric import SymmetricBoost
        if name=="symmetric060":
            return SymmetricBoost(seed=seed,adaptive=True).fit(x,y)
        if name=="maxbias061":
            return MaxBiasBoost(seed=seed,rounds=rounds,calibrate=False).fit(x,y)
        from boostpaths.pursuitpair import PursuitPairBoost
        from sklearn.model_selection import GroupKFold
        if time is not None:
            raise ValueError("Pursuit requires exchangeable calibration folds")
        folds=list(GroupKFold(3,shuffle=True,random_state=seed).split(x,y,g))
        return PursuitPairBoost(seed=seed,rule="strict" if name=="pursuit070" else "off").fit(x,y,folds=folds)
    if name in MIXES:
        m,c,kwargs=MIXES[name]
        cls=getattr(import_module("boostpaths."+m),c)
        import inspect
        args=dict(random_state=seed,n_estimators=rounds,**kwargs)
        if "patience" in inspect.signature(cls).parameters:
            args["patience"]=patience
        return cls(**args).fit(np.vstack([x,v]),np.r_[y,z],validation_indices=np.arange(len(v))+len(y))
    if name in TABLE:
        from boostpaths.weave_paths import WeaveBoost
        from boostpaths.strand_paths import StrandBoost
        cls=StrandBoost if name.endswith("261") else WeaveBoost
        k="tree" if name in ("bare262","tree261") else "strand"
        model=cls(n_estimators=rounds,patience=patience,random_state=seed,policy=k)
        if time is not None:
            return forward_family(model,x,y,cats,g,v,z,h,time,(k,))[k]
        return model.fit(x,y,eval_set=(v,z),cats=cats,entities=g,validation_entities=h)
    if name in RIVALS:
        return library(name,x,y,v,z,cats,seed,rounds,patience,j)
    if name not in SINGLE:
        raise ValueError(name)
    d,rate,l2,bins,minimum,_=GRID[j]
    args=dict(n_estimators=rounds,patience=patience,max_depth=d,learning_rate=rate,
              l2=l2,max_bins=bins,min_leaf=minimum)
    if name.endswith("252"):
        from boostpaths.cycle_paths import CycleBoost
        model=CycleBoost(mode=name[:-3],**args)
    elif name=="shared249":
        from boostpaths.shared_paths import SharedBoost
        model=SharedBoost(**args)
    elif name=="flat245":
        from boostpaths.angle_paths.model import AnglePath
        model=AnglePath(mode="flat",**args)
    else:
        from boostpaths.expression_paths import ExpressionBoost
        if j==0:
            args.update(max_depth=6,learning_rate=.10)
        model=ExpressionBoost(mode=name,seed=seed,**args)
        return model.fit(x,y,eligible=~np.isin(np.arange(x.shape[1]),cats),eval_set=(v,z))
    return model.fit(x,y,eval_set=(v,z))


def raw(name,model,a):
    if name=="constant":
        return np.full(len(a),model)
    if name=="catboost":
        return model.predict(a,prediction_type="RawFormulaVal",thread_count=1)
    if name=="lightgbm":
        return model.booster_.predict(a,raw_score=True,num_threads=1)
    if name=="xgboost":
        return model.predict(a,output_margin=True).astype(float)
    return model.decision_function(a)


def loss(y,f):
    if f.shape!=y.shape or not np.isfinite(f).all():
        raise ValueError("Invalid logits")
    return float(np.mean(np.logaddexp(0.,f)-y*f))


def calibrate(y,f):
    """Weakly regularized affine recalibration towards identity."""
    from scipy.optimize import minimize
    from scipy.special import expit
    if len(y)<8 or not np.ptp(y):
        return 1.,0.
    def objective(x):
        a,b=x
        z=a*f+b
        r=expit(z)-y
        return (np.logaddexp(0.,z)-y*z).sum()+2*((a-1)**2+b*b),np.array([r@f+4*(a-1),r.sum()+4*b])
    opt=minimize(objective,[1.,0.],jac=True,method="L-BFGS-B",bounds=[(0.,5.),(-5.,5.)])
    if not opt.success:
        raise ArithmeticError(opt.message)
    return tuple(map(float,opt.x))


@dataclass
class Predictor:
    name:str
    encoder:Encoder
    model:object
    native:bool
    slope:float=1.
    intercept:float=0.

    def design(self,X):
        x=self.encoder.transform(X,self.native)
        return native_data(x,self.name,self.encoder.cats) if self.native else x

    def predict(self,X):
        return self.slope*raw(self.name,self.model,self.design(X))+self.intercept


def fit_one(name,meta,train,val,rounds,patience,seed,j=0,common=False):
    encoder=Encoder().fit(train["x"],meta["cats"])
    native=name in RIVALS and not common
    predictor=Predictor(name,encoder,None,native)
    x=predictor.design(train["x"])
    y=train["y"]
    stop,cal=split_valid(val,seed)
    if name in TABLE:
        stop=np.ones(len(val["y"]),bool)
    z=val["y"][stop]
    v=predictor.design(val["x"][stop])
    cats=() if common and name in RIVALS+TABLE else encoder.cats
    predictor.model=fit_original(name,x,y,v,z,cats,train["g"],val["g"][stop],
             val["time"][stop] if "time" in val else None,seed,rounds,patience,j)
    if name not in TABLE+BASIC:
        f=predictor.predict(val["x"][cal])
        predictor.slope,predictor.intercept=calibrate(val["y"][cal],f)
    return predictor

