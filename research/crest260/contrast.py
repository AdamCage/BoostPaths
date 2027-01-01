"""Post hoc diagnostics of the loss-only ablation. No change to the primary comparisons."""
import csv
from research.crest260 import ledger as l
from research.energy255.tables import compare, to_csv


def summarize():
    with (l.OUT/"by_task.csv").open(newline="", encoding="utf-8") as src:
        v = {(r["task"], r["method"]): r for r in csv.DictReader(src)}
    tasks = sorted({t for t, m in v})
    l.require(len(tasks) == 23, "Ablation coverage")
    rows = []
    for m in ("crest", "scale", "base", *l.LIBS, "old_sieve", "old_solo"):
        d = [float(v[t, "loss"]["loss"])-float(v[t, m]["loss"]) for t in tasks]
        metrics = compare(d)
        # The post hoc scan is descriptive. Keep the primary family of tests unchanged.
        del metrics["p"]
        rows.append(dict(method="loss", rival=m, **metrics))
    return to_csv(rows)


if __name__ == "__main__":
    l.save(l.OUT/"posthoc.csv", summarize())
