"""Check the frozen release, fold hashes, table contents and paired intervals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
import study as s
import analysis as a

HERE=s.HERE
read=s.read


def check_tables():
    for name,data in a.results().items():
        pd.testing.assert_frame_equal(data,read(HERE/(name+".csv")),check_dtype=False,
                                      check_exact=False,atol=1.e-13,rtol=1.e-11)
    for batch in ("competitors","new","development","pfn"):
        meta=json.loads((HERE/(batch+"_inputs.json")).read_text())
        for path,h in meta["sha256_lf"].items():
            f=(HERE if batch=="pfn" else s.ROOT)/path
            assert s.digest(f)==h,path
    assert set(read(HERE/"competitors.csv").choice.unique())<=set(range(4))
    data=read(HERE/"new.csv")
    assert len(set(data.train_hash))==144
    assert data.groupby(["task","repeat"]).test_hash.nunique().max()==1
    assert set(data.B)=={64,128} and len(data)==864
    for name in ("new","development"):
        df=read(HERE/(name+".csv"))
        active=df[(df.model=="Max") & (df.fallback==0)]
        np.testing.assert_allclose(active.maximum-active.bias,active.residual,atol=1.e-12)
        assert active.alpha.between(0.,1.).all() and (active.bias>=0).all()
        for k in ("FB","Max"):
            selected=df[(df.model==k+"3") & (df.shared==1)]
            match=selected.merge(df[df.model==k],on=s.KEY,validate="1:1",suffixes=("_3",""))
            assert len(match)==len(selected)
            for col in a.METRICS:
                np.testing.assert_allclose(match[col],match[col+"_3"],atol=1.e-12)
    tasks=list(s.jobs("new"))
    for j in range(0,len(tasks),2):
        small,large=tasks[j:j+2]
        assert small[1:3]==large[1:3] and small[3]==64 and large[3]==128
        np.testing.assert_array_equal(small[6],large[6][:64])
        np.testing.assert_array_equal(small[7],large[7])
    print("All pairs, metadata, archived FB, constant profiles and nested row indices checked.")


def inference():
    raw=pd.concat([read(HERE/"new.csv"),read(HERE/"competitors.csv")])
    matrix=raw[raw.B==128].pivot(index=["task","repeat"],columns="model",values="loss")
    assert matrix.shape==(72,10) and matrix.notna().all().all()
    primary=read(HERE/"effects.csv").query("primary").set_index("term")
    assert len(primary)==2
    for name in ("FB","CatCV"):
        task=matrix.groupby(level=0).mean()
        diffs=(task.Max-task[name]).to_numpy()
        v=primary.loc["Max-"+name]
        ci=ttest_rel(task.Max,task[name]).confidence_interval(.975)
        np.testing.assert_allclose([v.delta,v.low975,v.high975],
                                   [np.mean(diffs),ci.low,ci.high],rtol=0.,atol=1.e-12)
        assert v.harm==sum(diffs>.01) and v.wins==sum(diffs< -1.e-12)
        count=sum(abs(sum(x*y for x,y in zip(sign,diffs)))>=abs(sum(diffs))-1.e-12
                  for sign in product((-1,1),repeat=12))
        assert np.isclose(count/4096,v.p_flip)
    print("Primary means, paired intervals, sign flips and harm counts verified.")


def replay(batch,workers,full):
    saved=read(HERE/(batch+".csv")).set_index(s.KEY+["model"])
    items=list(s.jobs(batch))
    if not full:
        items=[job for job in items if job[2]==0]
    with ProcessPoolExecutor(workers) as pool:
        rows=[row for block in pool.map(s.one,items,[batch]*len(items)) for row in block]
    table=pd.DataFrame(rows).set_index(s.KEY+["model"])
    cols=[c for c in table if c not in ("seconds","group_seconds")]
    pd.testing.assert_frame_equal(saved.loc[table.index,cols],table[cols],
                                  check_dtype=False,check_exact=False,rtol=1.e-10,atol=1.e-11)
    print("Replayed",batch,len(table),"results",flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--refit",type=int,default=0,help="parallel workers for numerical replay")
    arg.add_argument("--all",action="store_true",help="all repetitions instead of repeat zero")
    opts=arg.parse_args()
    check_tables()
    inference()
    if opts.refit:
        for batch in ("new","development","competitors"):
            replay(batch,opts.refit,opts.all)
