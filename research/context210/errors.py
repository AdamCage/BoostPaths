"""210. Post-hoc paired diagnostics from archived 200/208 development runs only."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median


RESULTS = Path(__file__).resolve().parents[2] / "results"
CSV = RESULTS / "210/errors.csv"
# The first three journals contain the exact CatBoost controls reused in 200.
JOURNALS = {
    182: "0e4856d72eb3f6216b6ad14b15dadd625e960b4a4421e459bbd21ac576e4831b",
    183: "2921cec3da7578e363ab292f5afa72342b9eb37567bed3c847e1766dfa8436c1",
    194: "475bca4ca1b02209affe2f7106b9b9219ebb11b8d5269213600f2b1c0aecf880",
    200: "57522208922a4f8bc220ac62abaf8cd6d64bbf67ca307b7e27c3ff2356186e9c",
    208: "bd01e4d510bcd8db14ed78fd6fc234e27aeaade087a656d2c3fca306b7a47c01",
}
# panel -> archived control, first training seed on the single outer split
PANELS = {"field": (182, 182011), "small": (183, 143011), "wide": (194, 194011)}
MATCH = ("data_hash", "design_hash", "training_hash", "split_hash", "groups_hash",
         "n_train", "n_test", "n_inner", "n_valid", "retained", "groups", "features", "slack")
METRICS = ("logloss", "auc", "brier")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _records(study, method, expected):
    data = (RESULTS / str(study) / "runs.jsonl").read_bytes().replace(b"\r\n", b"\n")
    require(sha256(data).hexdigest() == JOURNALS[study], f"Changed journal {study}")
    result = {}
    for r in map(json.loads, data.splitlines()):
        key = r["task"], r["seed"]
        if r["model"] != method or key not in expected:
            continue
        require(key not in result and all(len(r[k]) == 6 for k in
                ("rounds", "evaluated", "weights", "path_losses")), key)
        require(all(1 <= n <= e <= 768 and w >= 0 and isfinite(v)
                    for n, e, w, v in zip(r["rounds"], r["evaluated"], r["weights"],
                                          r["path_losses"], strict=True))
                and isclose(sum(r["weights"]), 1., abs_tol=1e-12), key)
        if method == "catboost":
            require(r["stages"] == ["search"]*6 + ["refit"]*6, key)
        else:
            require(all(0 <= modified <= (n+3)//4 and (i in (1, 5) or modified == 0)
                        for i, (modified, n) in enumerate(zip(r["aligned"], r["rounds"], strict=True))), key)
        result[key] = r
    require(result.keys() == expected, f"Missing paired runs in {study}")
    return result


def _archives():
    panels = json.loads((RESULTS/"200/protocol.json").read_bytes())["order"]
    require(panels == json.loads((RESULTS/"208/protocol.json").read_bytes())["order"]
            and {p: len(ts) for p, ts in panels.items()} == {"field": 25, "small": 34, "wide": 24},
            "Unexpected development panels")
    source = {t: p for p, tasks in panels.items() for t in tasks}
    require(len(source) == 83, "Nonunique source name")
    cat = {}
    for p, (study, first) in PANELS.items():
        keys = {(t, first+d) for t in panels[p] for d in (0, 3)}
        cat.update(_records(study, "catboost", keys))
    a = _records(200, "aligned", set(cat))
    h = _records(208, "hybrid", set(cat))
    require(len({x["data_hash"] for x in a.values()}) == 83, "Unexpected input reuse")
    for k, x in a.items():
        require(all(x[q] == cat[k][q] == h[k][q] for q in MATCH), f"Pair mismatch {k}")
        require(all(x[q][i] == h[k][q][i] for i in (0, 2, 3, 4)
                    for q in ("gates", "path_losses", "rounds", "evaluated")), f"Path drift {k}")
    for study in (200, 208):
        with (RESULTS/str(study)/"tasks.csv").open(newline="", encoding="utf-8") as f:
            table = list(csv.DictReader(f))
        index = {(r["task"], r["model"]): r for r in table}
        require(len(table) == len(index), "Duplicate task score")
        for model in (a, cat, h) if study == 208 else (a, cat):
            for t, p in source.items():
                first = PANELS[p][1]
                x, y = model[t, first], model[t, first+3]
                row = index[t, x["model"]]
                require(row["panel"] == p and x["data_hash"] == y["data_hash"]
                        and all(isclose((x[q]+y[q])/2, float(row[q]), rel_tol=6e-12, abs_tol=1e-13)
                                for q in METRICS), f"Published metric mismatch {t} {study}")
    return source, a, h, cat


def _slot(a, h, c):
    def weighted(r, values):
        return sum(w*v for w, v in zip(r["weights"], values, strict=True))

    def changed(r):
        return weighted(r, (v/n for v, n in zip(r["aligned"], r["rounds"], strict=True)))

    def gate(i):
        count, total, _, _ = a["gates"][i]
        require(0 < count and 0 <= total <= count, "Bad gate counts")
        return total/count

    stats = dict(ll_a=a["logloss"], ll_c=c["logloss"], ll_h=h["logloss"],
                 delta_ll=a["logloss"]-c["logloss"], delta_auc=a["auc"]-c["auc"],
                 delta_brier=a["brier"]-c["brier"], hybrid_ll=h["logloss"]-a["logloss"],
                 hybrid_auc=h["auc"]-a["auc"], hybrid_brier=h["brier"]-a["brier"],
                 delta_valid=min(a["path_losses"])-min(c["path_losses"]),
                 weight_screen=a["weights"][1]+a["weights"][5], weight_1=a["weights"][1],
                 weight_5=a["weights"][5], gate_1=gate(1), gate_5=gate(5),
                 changed_a=changed(a), changed_h=changed(h), projection_rms=a["shift"])
    for tag, r in (("a", a), ("c", c)):
        stats["rounds_"+tag] = weighted(r, r["rounds"])
        stats["cap_"+tag] = weighted(r, (v == 768 for v in r["evaluated"]))
        stats["near_"+tag] = weighted(r, (n > 718 for n in r["rounds"]))
        stats["hits_"+tag] = sum(v == 768 for v in r["evaluated"])
    return stats


def rows():
    source, a, h, cat = _archives()
    for task, panel in sorted(source.items()):
        s = PANELS[panel][1]
        keys = ((task, s), (task, s+3))
        x = a[task, s]
        summary = dict(task=task, panel=panel, seed_1=s, seed_2=s+3,
                       train=x["n_train"], test=x["n_test"], groups=x["groups"], features=x["features"],
                       expanded=int(x["features"] > x["groups"]), positives=x.get("positives", ""),
                       test_positives=x.get("test_positives", ""))
        slots = [_slot(a[k], h[k], cat[k]) for k in keys]
        summary.update({name: mean(slot[name] for slot in slots) for name in slots[0]})
        summary["same_predictions"] = sum(a[k]["pred_hash"] == h[k]["pred_hash"] for k in keys)
        for i, slot in enumerate(slots, 1):
            for name in ("delta_ll", "cap_a", "cap_c"):
                summary[f"{name}_{i}"] = slot[name]
        summary["cap_group"] = ("both" if summary["cap_c"] > .5 else "aligned") if (
            summary["cap_a"] > .5) else ("cat" if summary["cap_c"] > .5 else "neither")
        yield summary


def _render(data):
    f = StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
    writer.writeheader()
    for row in data:
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
    return f.getvalue().encode("ascii")


def diagnose(data):
    """Report source means, including sensitivity to conditioning on a fitted model."""
    print("subset n cat_wins mean_LL median_LL mean_AUC mean_Brier hybrid_minus_A min_LOO max_LOO")
    for name, select in (
        ("all", lambda r: True), ("A_only", lambda r: r["cap_group"] == "aligned"),
        ("both", lambda r: r["cap_group"] == "both"), ("neither", lambda r: r["cap_group"] == "neither"),
        ("A_only_25", lambda r: r["cap_a"] > .25 >= r["cap_c"]),
        ("A_only_75", lambda r: r["cap_a"] > .75 >= r["cap_c"]),
        ("A_10k", lambda r: r["train"] > 10000 and r["cap_a"] > .5),
        ("other_10k", lambda r: r["train"] > 10000 and r["cap_a"] <= .5),
        ("wide_8", lambda r: r["features"] > 24 and r["groups"] >= 8),
        ("wide_lt8", lambda r: r["features"] > 24 and r["groups"] < 8),
        ("expanded", lambda r: r["expanded"]), ("no_expansion", lambda r: not r["expanded"]),
        ("over24", lambda r: r["features"] > 24), ("up_to24", lambda r: r["features"] <= 24),
    ):
        subset = list(filter(select, data))
        loss = [r["delta_ll"] for r in subset]
        loo = [(sum(loss)-v)/(len(loss)-1) for v in loss]
        vals = [mean(loss), median(loss), *(mean(r[k] for r in subset)
                for k in ("delta_auc", "delta_brier", "hybrid_ll")), min(loo), max(loo)]
        print(name, len(loss), sum(v > 0 for v in loss), *(f"{v:+.6f}" for v in vals))


def verify():
    data = list(rows())
    require(_render(data) == CSV.read_bytes(), "Derived diagnostics differ")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="create a missing CSV")
    if parser.parse_args().build:
        contents = _render(list(rows()))
        CSV.parent.mkdir(exist_ok=True, parents=True)
        with CSV.open("xb") as file:
            file.write(contents)
    diagnose(verify())
