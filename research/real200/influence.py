"""Post-hoc sensitivity of the 200 macro log-loss differences to source selection."""
import argparse
import csv
from decimal import Decimal
from io import StringIO
from pathlib import Path
from statistics import mean, median
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.confirm143.check_bench import LIBS, _sha
from research.confirm143.check_scale import _protocol
from research.joint115.verify import RESULTS, require, table


OUT = RESULTS/"200"/"influence.csv"
RIVALS = ("shared", *LIBS)
EPS = Decimal("1e-12")
MARGIN = Decimal(".01")


def _scores():
    require(_sha(200) == "0be7648113b0a05441185cc10fe29e3b675cbf758551c21066adc184db794c82"
            and _sha(200, "tasks.csv") == "583e0c241b5571ec1a1a92a297254362184e6bf20a9831ce450dc4a0dd4024fa",
            "Changed 200 input")
    cfg = _protocol(200)
    panels = cfg["order"]
    group = {t: p for p, names in panels.items() for t in names}
    require({p: len(v) for p, v in panels.items()} == {"field": 25, "small": 34, "wide": 24}
            and len(group) == 83 and cfg["models"] == ["aligned", *RIVALS], "200 design")
    scores = {}
    for r in table(200, "tasks", 415):
        t, m = key = r["task"], r["model"]
        value = Decimal(r["logloss"])
        require(group[t] == r["panel"] and m in cfg["models"] and key not in scores
                and value.is_finite() and value >= 0, (key, "200 task row"))
        scores[key] = value
    return panels, group, scores


def _stats(values):
    n = len(values)
    wins = sum(d < -EPS for d in values)
    losses = sum(d > EPS for d in values)
    strong = sum(d <= -MARGIN for d in values)
    large_loss = sum(d >= MARGIN for d in values)
    return dict(n=n, delta=mean(values), median=median(values), wins=wins, losses=losses,
                ties=n-wins-losses, strong_wins=strong, strong_losses=large_loss,
                strong_win_share=Decimal(strong)/n, strong_loss_share=Decimal(large_loss)/n,
                strong_among_wins=Decimal(strong)/wins if wins else None)


def rows():
    panels, group, scores = _scores()
    results = []
    for m in RIVALS:
        gaps = {t: scores[t, "aligned"]-scores[t, m] for t in group}
        total = _stats(list(gaps.values()))
        results.append(dict(scope="all", panel="all", task="", rival=m, **total))
        # delta describes the named subset. without always uses the complement in all 83.
        sets = [(p, "", set(tasks)) for p, tasks in panels.items()]
        sets.extend((group[t], t, {t}) for t in group)
        for p, task, removed in sets:
            part = _stats([gaps[t] for t in sorted(removed)])
            kept = [v for t, v in gaps.items() if t not in removed]
            without = mean(kept)
            change = without-total["delta"]
            require(abs(change-(total["delta"]-part["delta"])*len(removed)/len(kept)) < Decimal("1e-20"),
                    (m, p, task, "deletion identity"))
            results.append(dict(scope="task" if task else "panel", panel=p, task=task, rival=m,
                                **part, n_without=len(kept), without=without, shift=change,
                                median_without=median(kept), sign_flip=int(without*total["delta"] < 0)))
    return results


def _bytes(data):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(data[-1]), lineterminator="\n")
    writer.writeheader()
    for r in data:
        writer.writerow({k: format(v, ".12g") if isinstance(v, Decimal) else v for k, v in r.items()})
    return stream.getvalue().encode()


def verify():
    data = rows()
    require(len(data) == 4*(1+3+83) and OUT.read_bytes() == _bytes(data), "200 influence table")
    refs = [r for r in table(200, "effects") if r["metric"] == "logloss"]
    lookup = {(r["panel"], r["rival"]): r for r in refs}
    require(len(refs) == len(lookup) == 16, "200 published comparisons")
    for row in data:
        if row["scope"] == "task":
            continue
        r = lookup.pop((row["panel"], row["rival"]))
        require(r["model"] == "aligned" and abs(Decimal(r["delta"])-row["delta"]) <= EPS
                and all(int(r[k]) == row[k] for k in ("wins", "losses")), ("200 comparison", row))
    require(not lookup, "200 unmatched comparison")
    print("200 verified 16 published contrasts, 332 task and 12 group deletions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    if parser.parse_args().build:
        OUT.write_bytes(_bytes(rows()))
    verify()
