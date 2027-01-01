"""Data custodian. Reconstruct D from authenticated original splits, keep test y separate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np

from .inventory import HERE, OUT, ROOT

PLAN=json.loads((HERE/"panels.json").read_bytes())
LOCAL=ROOT/"outputs/consolidation/c01/roles2"
SEED=PLAN["seed_roles"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(path, **arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        np.savez(f, **arrays)
    tmp=Path(f.name)
    if path.exists():
        if sha(path)!=sha(tmp):
            raise ValueError(f"Different input {path.name}")
        tmp.unlink()
    else:
        tmp.replace(path)
    return sha(path)


def safe_roles(groups, time=None):
    seen=set()
    last=None
    for j,g in enumerate(groups):
        if not len(g) or seen.intersection(g):
            raise ValueError("Empty role or group overlap")
        seen.update(g)
        if time is not None:
            t=time[j]
            if len(t)!=len(g) or not np.isfinite(t).all() or (last is not None and min(t)<=last):
                raise ValueError("Future leakage")
            last=max(t)


def save_roles(panel, task, fold, x, y, cats, group, parts, units=None, time=None, fields=None):
    """x carries unscaled numeric columns, categorical keys are opaque numbers, no target encoding."""
    name=f"{task}-{fold}"
    group=np.asarray(group)
    y=np.asarray(y,dtype=np.int64)
    x=np.array(x,dtype=float,order="C")
    if len(parts)!=3 or x.ndim!=2 or len(y)!=len(x) or len(group)!=len(y):
        raise ValueError("Shape")
    if not np.isin(y,[0,1]).all() or np.isinf(x).any():
        raise ValueError("Invalid data")
    if units is None:
        units=np.arange(len(y))
    fields=fields or [f"x{i}" for i in range(x.shape[1])]
    # Resolve exact input collisions *after* feature removals without seeing labels.
    bits=x.astype("<f4")
    bits[bits==0]=0
    bits[np.isnan(bits)]=np.nan
    ids=np.unique(bits.view(f"V{bits.strides[0]}").ravel(),return_inverse=True)[1].ravel()
    parts=list(parts)
    before=list(map(len,parts))
    for k in [1,0]:
        later=np.concatenate(parts[k+1:])
        hit=np.isin(ids[parts[k]],ids[later])
        if hit.any():
            parts[k]=parts[k][~np.isin(group[parts[k]],group[parts[k][hit]])]
    times=[time[r] for r in parts] if time is not None else None
    safe_roles([group[r] for r in parts], times)
    safe_roles([ids[r] for r in parts])
    safe_roles([units[r] for r in parts])
    if len(np.unique(y[parts[0]]))!=2:
        raise ValueError("Training requires both classes")
    meta=dict(task=task,fold=fold,family=PLAN["families"].get(task,task),panel=panel,
              before=before,n=list(map(len,parts)),p=x.shape[1],cats=list(map(int,cats)),
              fields=fields,temporal=time is not None,files={},groups=[],units=[])
    for k,role in enumerate(("train","valid","query")):
        r=parts[k]
        meta["groups"].append(len(np.unique(group[r])))
        meta["units"].append(len(np.unique(units[r])))
        a=dict(x=x[r],g=group[r],u=units[r],index=r)
        if time is not None:
            a["time"]=time[r]
        if k<2:
            a["y"]=y[r]
        meta["files"][role]=put(LOCAL/panel/role/(name+".npz"),**a)
    meta["files"]["truth"]=put(LOCAL/"vault"/panel/(name+".npz"), y=y[parts[2]])
    return meta


def read(meta,role):
    if role not in ("train","valid","query"):
        raise PermissionError("Test labels are scorer-only")
    path=LOCAL/meta["panel"]/role/f"{meta['task']}-{meta['fold']}.npz"
    if sha(path)!=meta['files'][role]:
        raise ValueError("Input changed")
    with np.load(path,allow_pickle=False) as f:
        if role=="query" and "y" in f.files:
            raise PermissionError("Labels in query")
        return dict(f)


def early():
    from sklearn.model_selection import StratifiedGroupKFold
    folder=ROOT/"data/public"
    for t in PLAN["D"]["early"]:
        if t=="south_german":
            a=np.loadtxt(folder/"SouthGermanCredit.asc",skiprows=1)
            cats=[0,2,3,5,6,8,9,11,13,14,16,18,19]
            y=1-a[:,-1]
        elif t=="wine_red":
            a=np.loadtxt(folder/"transfer/winequality-red.csv",skiprows=1,delimiter=";")
            y=(a[:,-1]>=6).astype(int)
            cats=[]
        else:
            a=np.loadtxt(folder/"transfer/data_banknote_authentication.txt",delimiter=",")
            y=a[:,-1]
            cats=[]
        x=a[:,:-1]
        groups=np.unique(x,axis=0,return_inverse=True)[1].ravel()
        outer=StratifiedGroupKFold(3,shuffle=True,random_state=SEED)
        for j,(pool,test) in enumerate(outer.split(x,y,groups)):
            inner=StratifiedGroupKFold(5,shuffle=True,random_state=SEED+j+1)
            train,val=next(inner.split(x[pool],y[pool],groups[pool]))
            yield save_roles("D",t,j,x,y,cats,groups,[pool[train],pool[val],test])


def historic():
    """Record the exact original indices during the archived offline checks."""
    from unittest.mock import patch
    from research.relay259 import data as a
    from research.external263 import data as b
    import pandas as pd
    result=[]
    def capture(task,j,frame,y,g,cats,parts,u=None):
        removed=PLAN["exclude"].get(task,[])
        current=frame.drop(columns=removed)
        names=list(current)
        cat=[k for k,n in enumerate(names) if n in cats]
        cols=[]
        for k,n in enumerate(names):
            # A bijection, not an order available to learners. Fit ranks on train only.
            values=current[n].to_numpy()
            if k in cat:
                values=pd.factorize(values,sort=True)[0].astype(float)
                values[values<0]=np.nan
            cols.append(values)
        x=np.column_stack(cols)
        if removed:
            from sklearn.model_selection import StratifiedGroupKFold
            bits=np.array(x,dtype="<f4",order="C")
            bits[bits==0]=0
            bits[np.isnan(bits)]=np.nan
            g=np.unique(bits.view(f"V{bits.strides[0]}").ravel(),return_inverse=True)[1].ravel()
            outer=StratifiedGroupKFold(3,shuffle=True,random_state=SEED)
            pool,test=list(outer.split(x,y,g))[j]
            inner=StratifiedGroupKFold(5,shuffle=True,random_state=SEED+j+1)
            train,val=next(inner.split(x[pool],y[pool],g[pool]))
            parts=[pool[train],pool[val],test]
        time=u if task in PLAN["temporal"] else None
        result.append(save_roles("D",task,j,x,y,cat,g,parts,u,time,names))

    orig_a,orig_b=a._fold,b._fold
    def first(t,j,panel,x,y,g,parts,cats,ref,check):
        info=orig_a(t,j,panel,x,y,g,parts,cats,ref,check)
        capture(t,j,x,y,g,[x.columns[i] for i in cats],parts)
        return info
    def second(t,j,x,y,cats,g,u,parts,check):
        info=orig_b(t,j,x,y,cats,g,u,parts,check)
        capture(t,j,x,y,g,cats,parts,u)
        return info
    with patch.object(a,"_fold",first),patch.object(b,"_fold",second):
        a.prepare(check=True)
        b.prepare(check=True)
    return result


def seal(panel,rows):
    keys={(r["task"],r["fold"]) for r in rows}
    if not rows or len(keys)!=len(rows) or any(r["panel"]!=panel for r in rows):
        raise ValueError("Coverage")
    path=OUT/f"{panel}.json"
    b=(json.dumps(rows,ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode()
    if path.exists() and path.read_bytes()!=b:
        raise ValueError("Panel already fixed")
    if not path.exists():
        path.write_bytes(b)
    print(panel,len(rows),len({r["family"] for r in rows}),sha(path))


if __name__=="__main__":
    seal("D",list(early())+historic())
