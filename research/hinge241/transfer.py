"""Descriptive audit of path selection after opening the 241 results."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/241"


def analyze():
    cfg = json.loads((OUT/"protocol.json").read_bytes())
    grouped = {s:[] for s in ("all","large","small")}
    sensitivity = {}
    for trial in map(json.loads,(OUT/"runs.jsonl").read_bytes().splitlines()):
        t = trial["task"]
        if t in cfg["shift"]:
            continue
        r = trial["records"]
        old, new = r["axis"], r["hinge"]
        # These refer to different estimands. Validation losses refer to
        # a single path. Test losses refer to the assembled model.
        delta = new["path_losses"][1]-old["path_losses"][1]
        loss = new["logloss"]-old["logloss"]
        fixed = new["logloss"]-r["slow"]["logloss"]
        point = (delta, loss, old["weights"][1], new["weights"][1])
        grouped["large" if t in cfg["cohorts"]["large"] else "small"].append(point)
        grouped["all"].append(point)
        sensitivity.setdefault(t,[]).append((*point,fixed))
    by_task = {t:tuple(map(mean,zip(*values))) for t,values in sensitivity.items()}
    for name,rows in [*grouped.items(),("tasks", list(by_task.values()))]:
        for win in (True,False):
            sub = [v for v in rows if (v[0]<0.)==win]
            yield (name,"better" if win else "other",len(sub),
                   sum(v[1]<0. for v in sub),sum(v[1]>0. for v in sub),
                   *(mean(x[i] for x in sub) for i in range(4)))
    for t in sorted(by_task,key=lambda t: -by_task[t][1])[:3]:
        yield ("loss", t,*by_task[t])
    for i,name in ((1,"axis"),(4,"slow")):
        worst = max(by_task,key=lambda t: abs(by_task[t][i]))
        yield ("drop_largest",name,worst,by_task[worst][i],
               mean(v[i] for t,v in by_task.items() if t!=worst))


if __name__=="__main__":
    print("Group / inner path 2 / count / test wins and losses / "
          "mean validation and test differences / mean original and new weights")
    for row in analyze():
        print(*(f"{v:.9f}" if isinstance(v,float) else v for v in row))
