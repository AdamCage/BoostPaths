"""244. Lock validation decisions before applying any new model to the test set."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import process_time_ns

from research.horizon244 import panel, search
from research.canopy243 import paired
from research.horizon244.search import old, OUT, PICKS, JOURNAL, source
from boostpaths.horizon_paths.model import choose, SETTINGS
import numpy as np


STAMP = OUT/"refit.json"
EXACT = OUT/"exact.jsonl"


def signature():
    files = ("research/horizon244/run.py","research/horizon244/panel.py",
             "research/horizon244/trees.py","research/horizon244/audit.md","research/canopy243/paired.py",
             *(f"src/boostpaths/horizon_paths/{s}.py" for s in ("__init__","model","radius","dual")))
    return dict(search=search.verify_stamp(),decisions=source.hash_file(PICKS),
                files={p:source.hash_file(p) for p in files},radii=panel.RADII,slack=panel.SLACK)


def details_for(key,trials):
    best = min(range(len(trials)),key=lambda i:trials[i]["loss"])
    return old.race._summary(trials,best,[len(trials)-1])


def select_pair(trials):
    # The additional procedure deliberately pays for four paths.
    members = [*trials["canopy"],*trials["free"]]
    if [(t["params"]["mode"],t["params"]["max_depth"],t["params"]["learning_rate"])
            for t in members]!=list(SETTINGS):
        raise ValueError("Changed adaptive candidates")
    loss,i,rounds = choose([t["curve"] for t in members])
    if members[i]["loss"]!=loss or members[i]["rounds"]!=rounds:
        raise ValueError("Adaptive path mismatch")
    return SETTINGS[i][0],i%2


def fits(records):
    picked,params = [],{}
    for t,s in old.CASES:
        by_mode = {}
        for m in old.ALL:
            key = t,s,m
            group = [r for k,r in sorted(records.items()) if k[:3]==key]
            trials = [r["trial"] for r in group]
            by_mode[m] = trials
            details = details_for(key,trials)
            index, = details["indices"]
            picked.append(dict(key=list(key),winner=index,rounds=details["rounds"][0],
                               curves=[trial["curve_hash"] for trial in trials]))
            params[key] = details,[r["ns"] for r in group]
        mode,index = select_pair(by_mode)
        if params[t,s,mode][0]["indices"]!=[index]:
            raise ValueError("Wrong single winner")
    if source.encode(picked)!=PICKS.read_bytes():
        raise ValueError("Wrong inner winners")
    return params


def structure(m):
    stats = dict(zip(old.STATS,m.counts_.sum(axis=0).tolist(),strict=True))
    for k in old.STATS[:-1]:
        stats[k] = int(stats[k])
    kinds = m.rules_[:,:,4]
    split = kinds>=0
    stats["below"] = int(np.sum((kinds[:,1:]>=0)&(kinds[:,1:]!=12)))
    stats["roots"] = int(np.sum((kinds[:,0]>=0)&(kinds[:,0]!=12)))
    stats["continued"] = int(np.sum((kinds[:,:kinds.shape[1]//2]!=12)&
                                  (split[:,1::2]|split[:,2::2])))
    if int(split.sum())!=sum(stats[k] for k in old.STATS[:3]):
        raise ValueError("Split counts")
    return dict(stats=stats,structure_hash=source.digest(m.rules_,m.values_,*m.thresholds_))


def refit(name,x,y,details):
    winner = details["trials"][details["indices"][0]]
    p,n = winner["params"],winner["rounds"]
    start = process_time_ns()
    if name in old.LIBS:
        native,_ = old.race.search.train(name,p,x,y,n,None,[])
        fitted = old.race.search.Ensemble(name,None,((native,False),),[1.])
    else:
        fitted = native = old.CanopyBoost(**dict(p,n_estimators=n)).fit(x,y)
    ns = process_time_ns()-start
    return fitted,native,ns


def job(key,params,meta):
    t,s,name = key
    old.warm()
    pack,actual = search.inputs(t,s)
    if actual!=meta:
        raise ValueError("Changed validation or final data")
    details,clock = params
    fitted,native,ns = refit(name,*pack[:2],details)
    if name in old.MODES:
        details.update(structure(fitted))
    scores,times = old.scores(fitted,pack,t,name in old.MODES)
    row = dict(task=t,seed=s,model=name,meta=meta,details=details,**scores,
               cpu=dict(search_ns=clock,refit_ns=ns,full_ns=ns+sum(clock),**times))
    extra = panel.measure(key,fitted,native,pack,scores["attribution"])
    losses = None
    if t in paired.TASKS and name in paired.MODELS:
        prob = np.clip(paired.expit(fitted.decision_function(pack[2])),1.e-15,1.-1.e-15)
        losses = -np.where(pack[3],np.log(prob),np.log1p(-prob))
        if losses.mean()!=row["logloss"]:
            raise ValueError("Unexpected individual losses")
    return json.loads(source.encode([row,extra])),losses


def contrasts(losses):
    """Average two per-example differences before clustering. No rows on disk."""
    output = []
    for t in paired.TASKS:
        pack,_ = search.inputs(t,old.data.SEEDS[0])
        clusters = paired._clusters(t,pack[2],pack[3])
        table = {m:sum(losses[t,s,m] for s in old.data.SEEDS)/2 for m in paired.MODELS}
        for rival in paired.RIVALS:
            output.append(paired._contrast(t,rival,table["canopy"]-table[rival],clusters))
    return paired.render(output)


def replay_check(pair,before):
    current,exact = pair
    row,archived = before
    comparable = lambda r:{k:v for k,v in r.items() if k!="cpu"}
    if comparable(current)!=comparable(row):
        raise ValueError(("Different refit",row["task"],row["seed"],row["model"]))
    if exact!=archived:
        raise ValueError(("Different explanation",exact["task"],exact["seed"],exact["model"]))


def calculate(params,workers,replay,stamp):
    prior = search.load_rows(search.PREVIOUS)
    if replay:
        before = search.load_rows(JOURNAL)
        extra = search.load_rows(EXACT)
    cache = Path("outputs/horizon244")/source.hash_file(STAMP)
    cache.mkdir(parents=True,exist_ok=True)
    old.warm()
    answer,losses = {},{}
    def priority(k):
        d = params[k][0]
        return (k[0]!="year",-d["rounds"][0],k[0]!="sgemm",k)
    with ProcessPoolExecutor(workers) as pool:
        running = {}
        for k in sorted(params,key=priority):
            path = cache/("full-%s-%d-%s.json"%k)
            if not replay and path.is_file() and (k[0] not in paired.TASKS or k[2] not in paired.MODELS):
                pair = json.loads(path.read_bytes())
                row = pair[0]
                if (row["task"],row["seed"],row["model"])!=k or row["meta"]!=prior[k]["meta"]:
                    raise ValueError("Changed job")
                if any(row["details"][field]!=v for field,v in params[k][0].items()):
                    raise ValueError("Changed cache")
                answer[k] = pair
            else:
                running[pool.submit(job,k,params[k],prior[k]["meta"])] = k,path
        for future in as_completed(running):
            k,path = running[future]
            pair,loss = future.result()
            if loss is not None:
                losses[k] = loss
            if replay:
                replay_check(pair,(before[k],extra[k]))
            else:
                tmp = path.with_suffix(".partial")
                tmp.write_bytes(source.encode(pair))
                tmp.replace(path)
            answer[k] = pair
            print(len(answer),*k,"CPU",round(pair[0]["cpu"]["full_ns"]/1.e9,2),flush=True)
    if source.encode(signature())!=stamp or STAMP.read_bytes()!=stamp:
        raise ValueError("Changed refit registration")
    differences = contrasts(losses)
    paired_file = OUT/"paired.csv"
    if not replay and not paired_file.exists():
        with paired_file.open("xb") as f:
            f.write(differences)
    if paired_file.read_bytes()!=differences:
        raise ValueError("Different paired sensitivity")
    if not replay:
        for i,path in enumerate((JOURNAL,EXACT)):
            with path.open("xb") as f:
                f.write(b"".join(source.encode(answer[k][i]) for k in old.keys()))
    print("Replicated" if replay else "Evaluated",len(answer),"refits and exact reference audits.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("freeze","build","replay"):
        mode.add_argument("--"+flag,action="store_true")
    parser.add_argument("--workers",type=int,default=10)
    args = parser.parse_args()
    stamp = source.encode(signature())
    params = fits(search.inner(search.verify_stamp()))
    if args.freeze:
        with STAMP.open("xb") as f:
            f.write(stamp)
        return
    if STAMP.read_bytes()!=stamp:
        raise ValueError("Changed protocol")
    if args.build and (JOURNAL.exists() or EXACT.exists()):
        raise FileExistsError("Use --replay")
    if args.build or args.replay:
        calculate(params,args.workers,args.replay,stamp)
    from research.horizon244.check import check_runs
    print("Validated",len(check_runs()),"long paths and their short controls.")


if __name__=="__main__":
    main()
