"""Audit all binary choices independently of training. Python standard library only."""
from math import sqrt
from statistics import mean, stdev
from pathlib import Path
import sys

if __name__=="__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_scale import _protocol
from research.confirm143.check_bench import _csv
from research.joint115.verify import archive, require, student

N = 4096
ALL = (1<<N)-1
ORDERS = ("D_AR","D_R","all_AR","all_R")
MODELS = (*ORDERS,"catboost_4","catboost_8","lightgbm_4","lightgbm_8","xgboost_4","xgboost_8")


def mask(v):
    require(len(v)==N//4 and all(k in "0123456789abcdef" for k in v),"224 binary masks")
    return int(v,16)


def choice_error(truth,choice,v,w,a,b):
    # Positive bits denote true expert V or learned expert A, respectively.
    good = 0
    for target,expected in ((truth,v),(ALL^truth,w)):
        for observed,predicted in ((choice,a),(ALL^choice,b)):
            if expected==predicted:
                good += (target & observed).bit_count()
    return 1-good/N


def check224():
    stamp = _protocol(224)
    seeds = list(range(224011,224075))
    require(stamp["order"]==seeds and stamp["models"]==list(MODELS) and
            stamp["metric"]=="error" and stamp["primary"]=="D_AR","224 protocol")
    errors = {k:[] for k in MODELS}
    found = {k:0 for k in ORDERS}
    tasks = []
    for seed,r in zip(seeds,archive(224,len(seeds)),strict=True):
        require(r["seed"]==seed and set(r["rules"])==set(ORDERS) and
                set(r["choices"])==set(MODELS),"224 design")
        cols = r["fields"]
        v,w = cols[4:]
        a,b = r["experts"]
        require(a!=b and len(set(cols))==6 and set([*cols,a,b])<=set(range(24)),"224 fields")
        f,s = mask(r["focus"]),mask(r["sample"])
        require(0<(f&s).bit_count()==r["common"] and
                f.bit_count()==s.bit_count()==r["sample_size"]<N,"224 matched sizes")
        truth = mask(r["truth"])
        first = r["rules"][ORDERS[0]]
        for k in MODELS:
            ok = None
            if k in ORDERS:
                rule = r["rules"][k]
                terms = set(rule["columns"])
                require(rule["left"]==first["left"] and rule["right"]==first["right"] and
                        [rule[q]["column"] for q in ["left","right"]]==[a,b] and
                        not terms.intersection({a,b}) and terms<=set(range(24)) and
                        1<=len(terms)==len(rule["columns"])==len(rule["cuts"])<=4 and
                        all(0<u<96 for u in rule["cuts"]) and rule["orientation"] in (-1,1),
                        (seed,k,"rule"))
                ok = int({a,b}=={v,w} and terms==set(cols[:4]))
                found[k]+=ok
            value = choice_error(truth,mask(r["choices"][k]),v,w,a,b)
            tasks.append(dict(seed=seed,model=k,error=value,found=ok))
            errors[k].append(value)
    _csv(224,"tasks","seed model",tasks)
    means = []
    critical = student(63,1.-.025/9)
    for k in MODELS:
        diff = [u-v for u,v in zip(errors["D_AR"],errors[k],strict=True)]
        width = critical*stdev(diff)/sqrt(len(diff))
        means.append(dict(model=k,error=mean(errors[k]),found=found.get(k),delta=mean(diff),
                          low=mean(diff)-width,high=mean(diff)+width,
                          wins=sum(v<0 for v in diff),losses=sum(v>0 for v in diff)))
    _csv(224,"means","model",means)
    contrast = mean(errors["D_AR"])-mean(errors["D_R"])-mean(errors["all_AR"])+mean(errors["all_R"])
    print("224 verified 640 sets of choices, 2,621,440 routes.")
    print("224 negative upper bounds",sum(m["high"]<0 for m in means[1:]),"of 9, interaction",contrast)


if __name__=="__main__":
    check224()
