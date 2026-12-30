"""Cross-check 173 against the stronger of the two explicit CatBoost settings from 174."""
import csv
from io import StringIO
from math import sqrt
from pathlib import Path
from statistics import mean, median, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.confirm143.check_bench import SIGNS, _hits
from research.joint115.verify import RESULTS, archive, require, student


OUT = RESULTS/"173/paired.csv"
RIVALS = ("cat10", "lightgbm", "xgboost")


def scores():
    inputs = {}
    for study, count, methods in ((172, 168, RIVALS[1:]), (173, 84, ("ladder",)), (174, 56, ("cat10",))):
        for r in archive(study, count):
            if r["model"] in methods:
                inputs[r["task"], r["seed"], r["model"]] = r
    sources = sorted({t for t, _, _ in inputs})
    require(len(sources) == 14 and len(inputs) == 112, "Cross-study coverage")
    values = {}
    for t in sources:
        common = set()
        for m in ("ladder", *RIVALS):
            pair = [inputs[t, s, m] for s in (169011, 169014)]
            common.update((r["data_hash"], r["split_hash"], r["design_hash"], r["groups_hash"]) for r in pair)
            a, b = [v["attribution"] for v in pair]
            n = a["n"]
            values[t, m] = dict(logloss=mean(r["logloss"] for r in pair),
                                fraction90=(a["size_sum"]+b["size_sum"])/(2*n*a["groups"]),
                                top3=mean(_hits(a["top"], b["top"]))/3,
                                mask_win=(a["mask_points"]+b["mask_points"])/(256*n))
        require(len(common) == 1, t)
    return sources, values


def report():
    tasks, values = scores()
    out = []
    for metric, direction in {"logloss": 1, **SIGNS}.items():
        for rival in RIVALS:
            d = [direction*(values[t, "ladder"][metric]-values[t, rival][metric]) for t in tasks]
            pred = metric == "logloss"
            delta = mean(d)
            err = student(len(d)-1, 1-.025/3 if pred else 1-.05/9)*stdev(d)/sqrt(len(d))
            deletion = {t: mean(d[:j]+d[j+1:]) for j, t in enumerate(tasks)}
            out.append(dict(metric=metric, rival=rival, delta=delta, median=median(d),
                            lower=delta-err if pred else None, upper=delta+err,
                            wins=sum(v < -1e-12 for v in d), losses=sum(v > 1e-12 for v in d),
                            min_loo=min(deletion.values()), max_loo=max(deletion.values()),
                            removed_at_max=max(deletion, key=deletion.get),
                            passes=delta+err < (0 if pred else .03)))
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=out[0], lineterminator="\n")
    writer.writeheader()
    for r in out:
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in r.items()})
    return buffer.getvalue().encode()


def check():
    require(OUT.read_bytes() == report(), "Stale pooled comparison")


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        with OUT.open("xb") as f:
            f.write(report())
    check()
