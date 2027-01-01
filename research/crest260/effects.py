"""Separate changes in the magnitude and composition of the fitted budget mixture."""
from statistics import mean

from research.crest260.ledger import require


def decomposition(profile):
    rows = {}
    for r in profile:
        if r["method"] in ("crest", "loss", "base", "scale"):
            rows.setdefault((r["task"], r["fold"], r["half"]), {})[r["method"]] = r
    results = []
    for (task, j, side), by_mode in sorted(rows.items()):
        c, loss, scale, base = [by_mode[k] for k in ("crest", "loss", "scale", "base")]
        require(abs(scale["tail"]-scale["total"]**2*base["tail"]) < 1.e-10, "Invalid affine control")
        u, v = c["total"]**2, loss["total"]**2
        a, b = c["tail"], loss["tail"]
        magnitude, shape = "", ""
        if min(u, v) > 0.:
            magnitude = (u-v)*(a/u+b/v)*.5
            shape = (u+v)*(a/u-b/v)*.5
            require(abs(a-b-magnitude-shape) < 1.e-10, "Tail decomposition")
        results.append(dict(task=task, fold=j, half=side, tail_change=a-b, magnitude=magnitude,
                            shape=shape, train_robust=c["robust"]-loss["robust"],
                            train_margin=c["margin"]-loss["margin"]))
    return results


def transfer(decomposed, task_rows):
    results = []
    for v in task_rows:
        task = v["task"]
        rows = [r for r in decomposed if r["task"] == task]
        valid = [r for r in rows if r["shape"] != ""]
        require(len(rows) == 6, "Two calibrations per fold")
        results.append(dict(task=task, exclusions=6-len(valid),
                            magnitude=mean(r["magnitude"] for r in valid) if valid else "",
                            shape=mean(r["shape"] for r in valid) if valid else "",
                            train_robust=mean(r["train_robust"] for r in rows),
                            train_margin=mean(r["train_margin"] for r in rows),
                            log_loss=v["vs_loss"],
                            **{k: v[k+"_vs_loss"] for k in ("mass90", "fixed10", "free10", "relative")}))
    return results
