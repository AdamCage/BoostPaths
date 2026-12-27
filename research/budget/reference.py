"""Refit the standard 1,000-tree CatBoost on the new development permutations."""
from panel import HERE, ROOT, digest, jobs
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter
import argparse
import json
import pandas as pd
import fresh_cat


def reference(workers):
    items = list(jobs())
    assert len(items)==168 and fresh_cat.catboost.__version__=="1.2.10"
    meta = fresh_cat.sources()
    for path in (HERE/"reference.py", HERE/"panel.py"):
        meta["sha256_lf"][path.relative_to(ROOT).as_posix()]=digest(path)
    out = HERE/"cat.csv"
    meta_path = HERE/"cat_inputs.json"
    old = {}
    if out.exists():
        assert json.loads(meta_path.read_text()) == meta
        for row in pd.read_csv(out,float_precision="round_trip").to_dict("records"):
            key = fresh_cat.key(row)
            assert key not in old
            old[key]=row
    else:
        meta_path.write_text(json.dumps(meta,indent=2)+"\n")
    for item in items:
        if item[:4] in old:
            row = old[item[:4]]
            assert all(row[k]==v for k,v in fresh_cat.metadata(item).items())
            assert row["fold_hash"]==fresh_cat.fold_hash(item[-2])
    start=perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(fresh_cat.one,item):item[:4] for item in items if item[:4] not in old}
        for f in as_completed(futures):
            entry = f.result()
            assert fresh_cat.key(entry)==futures[f]
            old[futures[f]]=entry
            if len(old)%8==0 or len(old)==1:
                fresh_cat.write(pd.DataFrame([old[j[:4]] for j in items if j[:4] in old]),out)
                print(len(old),"/",len(items),round(perf_counter()-start,1),"s",flush=True)
    assert set(old)=={j[:4] for j in items}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=5)
    reference(parser.parse_args().workers)
