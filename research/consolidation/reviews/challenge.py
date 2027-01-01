"""Independent arithmetic checks of archived paired panels. No training or raw data."""
import argparse
import csv
import io
import itertools
from collections import defaultdict
from math import comb, fsum
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "results"
LIB = "catboost lightgbm xgboost"


def contrast(n, candidate, rivals, expected, *, rule="", subset=None):
    filename = "by_task.csv" if n >= 261 else "panel.csv" if n == 252 else "tasks.csv"
    file = RESULTS / str(n) / filename
    data = defaultdict(lambda: defaultdict(list))
    with file.open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            if rule and row.get("rule", row.get("phase")) != rule:
                continue
            method = row.get("method", row.get("model"))
            if not subset or row["task"] in subset:
                data[method][row["task"]].append(float(row.get("loss", row.get("logloss"))))
    if n == 131:
        native = data["catboost_native"]
        if len(native) != 19:
            raise ValueError("131 native coverage")
        data["native_or_numeric"] = {**data["catboost"], **native}
    keys = sorted(data[candidate])
    if len(keys) != expected:
        raise ValueError((n, candidate, keys))

    def avg(a):
        if len(a) != (3 if n == 252 else 1):
            raise ValueError(("replicates", n, a))
        return fsum(a) / len(a)

    for rival in rivals.split():
        if keys != sorted(data[rival]):
            raise ValueError((n, rival, keys))
        d = {t: avg(data[candidate][t]) - avg(data[rival][t]) for t in keys}
        wins = sum(a < -1e-12 for a in d.values())
        losses = sum(a > 1e-12 for a in d.values())
        m = wins + losses
        p = min(1., 2 * sum(comb(m, i) for i in range(min(wins, losses)+1)) / 2**m)
        total = fsum(d.values())
        row = dict(study=n, file=filename, rule=rule, candidate=candidate, reference=rival,
                   tasks=expected, mean=total/expected, median=median(d.values()),
                   wins=wins, ties=expected-m, losses=losses, sign_p=p,
                   best=min(d, key=d.get), worst=max(d, key=d.get))
        for k in (1, 2):
            omitted = [(total - fsum(d[t] for t in omit)) / (expected-k)
                       for omit in itertools.combinations(keys, k)]
            row[f"without{k}_min"] = min(omitted)
            row[f"without{k}_max"] = max(omitted)
        yield row


def checks():
    yield from contrast(131, "adaptive", LIB+" paired native_or_numeric", 20)
    yield from contrast(200, "aligned", "shared "+LIB, 83)
    for rule in ("fixed", "tuned"):
        yield from contrast(203, "aligned", LIB, 25, rule=rule)
        yield from contrast(233, "pure", LIB, 3, rule=rule)
        yield from contrast(239, "shrink", "axis "+LIB, 3, rule=rule)
    yield from contrast(230, "smooth", "scaled ridge "+LIB, 108)
    yield from contrast(231, "joint", "pure scaled smooth "+LIB, 108)
    yield from contrast(232, "pure", "bridge main full blend "+LIB, 108)
    yield from contrast(238, "shrink", "axis faster once triple "+LIB, 108)
    yield from contrast(252, "cycle", "clip common axis "+LIB, 18, rule="first")
    for rule in ("mean", "avgfull"):
        yield from contrast(252, "cycle", LIB, 18, rule=rule)
    yield from contrast(261, "strand", "tree diagonal single "+LIB, 23)
    yield from contrast(262, "weave", "bare strand defer shrink "+LIB, 23)
    yield from contrast(263, "weave", "bare strand "+LIB, 9)
    yield from contrast(264, "cohort", "weave balanced global "+LIB, 9)
    yield from contrast(264, "cohort", "weave balanced global "+LIB, 4,
                        subset={"mice", "musk", "parkinson", "circor"})
    yield from contrast(265, "profile", "after residual bare defer weave "+LIB, 23)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    rows = list(checks())
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in r.items()})
    out = HERE / "challenge.csv"
    if parser.parse_args().write:
        out.write_bytes(buf.getvalue().encode())
    if out.read_text(encoding="utf-8") != buf.getvalue():
        raise ValueError("Archived comparisons differ")
    print(f"{len(rows)} historical contrasts verified")


if __name__ == "__main__":
    main()
