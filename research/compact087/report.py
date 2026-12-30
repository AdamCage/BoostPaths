"""Reproduce the 079 estimands and simultaneous harm bounds for 087."""
from research.explain079 import attribution as a
from research.explain079 import report as prior
from research.explain079.report import METHODS, SEEDS
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t


# Positive values are worse for CompactBoost. The family includes both internal controls.
HARM = {"fraction90": 1, "top3": -1, "mask_win": -1}
PROFILES = ("n_train", "width", "groups", "data_hash", "inner_hash")


def scores(labels, logits):
    y = np.asarray(labels, dtype=float)
    f = np.asarray(logits, dtype=float)
    if (f.shape != y.shape or f.ndim != 1 or len(f) < a.N_TEST or
            not np.isfinite(f).all() or not np.isin(y, (0, 1)).all()):
        raise ValueError("Invalid prediction diagnostic")
    return [float(np.logaddexp(0, (1 - 2*y) * f).mean()), float(np.mean((expit(f) - y)**2))]


def harm_bounds(table):
    """Paired one-sided t bounds. Never use rows, refits or masks as replication."""
    n = table.task.nunique()
    if len(table) != 6*n or n < 2 or set(table.model) != {*METHODS, "compact"}:
        raise ValueError("Incomplete panel")
    critical = t.ppf(1 - 0.05/(len(METHODS)*len(HARM)), df=n-1)
    rows = []
    for metric, sign in HARM.items():
        pivot = table.pivot(index="task", columns="model", values=metric)
        if not np.isfinite(pivot).all().all():
            raise ValueError("Missing or non-finite task score")
        for name in METHODS:
            diff = sign * (pivot.compact - pivot[name])
            upper = diff.mean() + critical * diff.std(ddof=1) / np.sqrt(n)
            eligible = table[table.model.isin(["compact", name])]
            complete = n == 20
            if metric in ("fraction90", "top3"):
                field = "active90" if metric == "fraction90" else "top3_rows"
                complete &= bool((eligible[field] == a.N_TEST).all())
            checks = {f"pass_{p}pp": complete and upper < p/100 for p in (0, 1, 2, 3, 5)}
            rows.append(dict(metric=metric, competitor=name, tasks=n, complete=complete,
                             harm=diff.mean(), upper=upper, critical=critical,
                             worse=int((diff > a.EPS).sum()), better=int((diff < -a.EPS).sum()),
                             worst=diff.idxmax(), worst_harm=diff.max(), **checks))
    return pd.DataFrame(rows)


def match(meta, expected):
    for field in PROFILES:
        if meta[field] != expected[field]:
            raise ValueError(f"{meta['task']}/{meta['seed']}: different {field}")
    if meta["full_hash"] != expected["full_hash"]:
        raise ValueError(f"{meta['task']}: different 071 test set or labels")


def index_records(rows, expected, version):
    by_id, profile = {}, {}
    for row in rows:
        key = row["task"], row["seed"]
        if (key in by_id or key not in expected or row["model"] != "compact"
                or row["version"] != version):
            raise ValueError(f"Unexpected run {key}")
        if (row["max_columns"] not in range(5) or "state" in row["counts"]
                or bool(row["max_columns"]) != bool(row["counts"])):
            raise ValueError("Unexpected recurrent or wide correction")
        match(row, expected[key])
        proof = (row["hashes"], row["sample_y"], row["n_test"])
        if profile.setdefault(key[0], proof) != proof:
            raise ValueError(f"{key}: different test or design between seeds")
        by_id[key] = row
    if by_id.keys() != expected.keys():
        raise ValueError("Missing CompactBoost runs")
    return by_id


def inspect_pair(first, second):
    """Read both fits through the original 079 native-output schema."""
    n, g = a.N_TEST, first["groups"]
    stats, common, native, grouped = [], [], [], []
    for r in (first, second):
        # 079 uses this tag only to select the 18-column native masking schema.
        metrics, phi = prior.summarize(dict(r, model="pulse"))
        raw = np.asarray(r["native"])
        group = prior._array(r, "grouped", (n, g))
        origin = prior._array(r, "grouped_base", (4,))
        full = prior._array(r, "test_logits", (r["n_test"],))
        if (not np.allclose(full[:n], r["f"], rtol=0, atol=1e-10)
                or not np.allclose(origin, r["base"], rtol=0, atol=1e-8)):
            raise ValueError("Different prediction endpoints")
        err = np.abs(group.sum(axis=1) + origin.mean() - r["f"]).max()
        if err > 1e-8 or not np.abs(group).sum():
            raise ValueError("Invalid grouped attribution")
        if r["width"] == g and not np.allclose(raw, group, rtol=0, atol=1e-10):
            raise ValueError("Ungrouped game changed")
        for kind in ("columns", "groups"):
            check = dict(r["oracle"][kind], task=r["task"], model=r["model"])
            d, width = check["changed"], r["width" if kind == "columns" else "groups"]
            if not 0 <= d <= width or (d <= 10) != ("exact" in check):
                raise ValueError("Incomplete coalition check")
            if d <= 10:
                target = prior._array(check, "exact", (width,))
                estimated = prior._array(check, "estimate", (width,))
                if (np.max(np.abs(target - estimated)) > 1e-8
                        or abs(target.sum() + r["base"][0] - r["f"][0]) > 1e-8):
                    raise ValueError("Failed coalition check")
        weights = np.asarray(r["weights"])
        rounds = np.asarray(r["rounds"])
        if (weights.ndim != 1 or len(weights) == 0 or weights.shape != rounds.shape
                or not np.isfinite(weights).all() or (weights < 0).any()
                or abs(weights.sum() - 1) > 1e-10 or rounds.dtype.kind not in "iu" or (rounds < 1).any()):
            raise ValueError("Invalid path settings")
        loss, brier = prior._array(r, "test_scores", (2,))
        if loss < 0 or not 0 <= brier <= 1:
            raise ValueError("Invalid full test diagnostic")
        metrics.update(full_logloss=loss, full_brier=brier, group_error=err,
                       group_fraction90=a.compactness(group)[0], group_agree=a.stability(group, phi)[0],
                       permutation_l1=np.abs(group - phi).sum()/np.abs(group).sum(),
                       aggregation_l1=np.abs(group - raw).sum()/np.abs(group).sum())
        stats.append(metrics)
        common.append(phi)
        native.append(raw)
        grouped.append(group)
    overlap, signed, count = a.stability(*common)
    result = dict(task=first["task"], model="compact", n_train=first["n_train"], width=first["width"],
                  groups=g, top3=overlap, signed_top3=signed, top3_rows=count)
    for key in stats[0]:
        agg = max if key.endswith("error") else np.mean
        result[key] = agg([s[key] for s in stats])
    result["native_top3"], _, result["native_top3_rows"] = a.stability(*native)
    result["group_top3"], _, result["group_top3_rows"] = a.stability(*grouped)
    return result


def tables(rows, baseline, controls, expected, version):
    index = index_records(rows, expected, version)
    outcomes = [inspect_pair(*[index[task, s] for s in SEEDS]) for task in baseline.task.unique()]
    frame = pd.concat([pd.DataFrame(outcomes), baseline], ignore_index=True)
    diag = []
    for r in rows + controls:
        y = index[r["task"], r["seed"]]["sample_y"]
        loss, brier = scores(y, r["f"])
        diag.append(dict(task=r["task"], model=r["model"], loss32=loss, brier32=brier))
    paired = pd.DataFrame(diag).groupby(["task", "model"], as_index=False).mean()
    frame = frame.merge(paired, on=["task", "model"], validate="1:1").sort_values(["task", "model"])
    agg = {k: "max" if k.endswith("error") else "mean"
           for k in frame if k not in ("model", "task", "width", "n_train", "groups")}
    summary = frame.groupby("model", as_index=False).agg(agg)
    return {"tasks": frame, "summary": summary, "effects": harm_bounds(frame)}


def save_or_check(results, folder, write):
    for key, frame in results.items():
        payload = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        path = folder / (key + ".csv")
        if write:
            path.write_bytes(payload)
        elif path.read_bytes() != payload:
            raise ValueError(f"Recalculation mismatch for {path}")
    print(results["summary"][["model", *HARM, "loss32", "brier32"]].round(6).to_string(index=False))
    print(results["effects"][["metric", "competitor", "harm", "upper", "pass_3pp"]]
          .round(6).to_string(index=False))
