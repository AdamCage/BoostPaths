"""Independent CPU ceilings on responses simulated on the pilot matrices."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import budget69 as budget
import numpy as np
import pandas as pd
from analysis69 import HERE, compare, output
from control69 import cases
from pilot69 import loss

KEYS = ["task", "law", "repeat", "balanced", "B"]
GROUP = [*KEYS, "model"]
DEST = HERE / "sim_curve.csv.gz"


def signature():
    return hashlib.sha256(
        budget.signature("transfer").encode()
        + b"".join(
            (HERE / k).read_bytes().replace(b"\r\n", b"\n")
            for k in ("sim69.py", "control69.py")
        )
    ).hexdigest()


def ident(case):
    return tuple(case[:5])


def job(case):
    pair, batch = case[-2:]
    x, y, test, p, folds, seed = batch
    assert folds and np.all((0 < p) & (p < 1))
    row = dict(zip(KEYS, ident(case), strict=True))
    row.update(
        seed=seed,
        p=x.shape[1],
        test=len(p),
        case_hash=budget.digest(
            np.concatenate([x.ravel(), y, test.ravel(), p, np.array(pair)])
        ),
    )
    zero = np.full(len(p), np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5)))
    rows = []
    for method in np.random.default_rng([seed, 640489]).permutation(budget.METHODS):
        method = str(method)
        sequence = budget.series(method, x, y, folds, seed, test)
        initial = {
            "step": 0,
            "member_seed": seed,
            "fit_ns": 0,
            "pred_ns": 0,
            "digest": budget.digest(zero),
            "targeted": 0,
        }
        for data, z in [(initial, zero), *sequence]:
            kept = {k: data[k] for k in initial}
            rows.append({**row, **kept, "model": method, "loss": loss(p, z)})
    return rows


def run(workers):
    version = signature()
    place = budget.OUT / "sim"
    place.mkdir(parents=True, exist_ok=True)

    def dest(key):
        return place / ("_".join(map(str, key)) + ".json")

    keys = []
    with ProcessPoolExecutor(
        workers, initializer=budget.warm, initargs=("transfer",)
    ) as pool:
        futures = {}
        for case in cases(690203, 1):
            key = ident(case)
            keys.append(key)
            if not dest(key).exists():
                futures[pool.submit(job, case)] = key
        assert len(set(keys)) == len(keys) == 360
        print("jobs", len(futures), version, flush=True)
        for i, future in enumerate(as_completed(futures), 1):
            target = dest(futures[future])
            temp = target.with_suffix(".tmp")
            temp.write_text(
                json.dumps(
                    {"signature": version, "rows": future.result()},
                    default=lambda v: v.item(),
                ),
                encoding="utf8",
            )
            temp.replace(target)
            if i % 45 == 0:
                print("completed", i, flush=True)
    rows = []
    for key in keys:
        d = json.loads(dest(key).read_text(encoding="utf8"))
        assert d["signature"] == version and all(
            tuple(r[k] for k in KEYS) == key for r in d["rows"]
        )
        rows.extend(d["rows"])
    df = pd.DataFrame(rows).sort_values([*GROUP, "step"])
    df.to_csv(
        DEST,
        index=False,
        float_format="%.17g",
        compression={"method": "gzip", "mtime": 0},
    )
    run_info = {
        "jobs": len(keys),
        "workers": workers,
        "points": len(df),
        "signature": version,
    }
    (HERE / "sim_run.json").write_text(
        json.dumps(run_info, indent=2) + "\n", encoding="utf8"
    )


def load():
    run_info = json.loads((HERE / "sim_run.json").read_text(encoding="utf8"))
    import version69

    version69.verify()
    assert run_info["signature"] in (signature(), version69.SIM)
    z = pd.read_csv(DEST)
    assert (
        len(z) == run_info["points"] and len(z.groupby(KEYS)) == run_info["jobs"] == 360
    )
    assert z.groupby(KEYS).case_hash.nunique().eq(1).all()
    assert z.groupby(KEYS).model.nunique().eq(len(budget.METHODS)).all()
    assert set(z.model) == set(budget.METHODS)
    assert z.groupby(KEYS + ["step"]).member_seed.nunique().eq(1).all()
    assert z.step.eq(z.groupby(GROUP).cumcount()).all()
    assert (
        z.groupby(GROUP)[["fit_ns", "pred_ns"]].diff().fillna(0.0).ge(0.0).all().all()
    )
    cap = z.p.map(budget.ceiling)
    end = z.groupby(GROUP).tail(1)
    assert (end.fit_ns >= cap.loc[end.index]).all()
    assert (z.drop(end.index).fit_ns < cap.drop(end.index)).all()
    assert z[z.step == 0].groupby(KEYS).digest.nunique().eq(1).all()
    assert z.groupby(["law", "task", "balanced"]).B.nunique().eq(2).all()
    return z, cap


def collapse(data):
    for law, f0 in [*data.groupby("law"), ("all", data)]:
        for b in (0, 64, 128):
            f = f0[f0.B == b] if b else f0
            for balance in (-1, 0, 1):
                g = f if balance < 0 else f[f.balanced == balance]
                q = g.groupby(["task", "model"]).loss.mean().unstack()
                assert len(q) == 18 and q.notna().all().all()
                for other in budget.METHODS[1:]:
                    yield {
                        "law": law,
                        "B": b,
                        "balanced": balance,
                        "other": other,
                        **compare(
                            q.Probe,
                            q[other],
                            0.975 if other in ("Gate", "CatWide") else 0.95,
                        ),
                    }


def analyze(check):
    z, cap = load()
    kept = z[z.fit_ns <= cap].groupby(GROUP).tail(1)
    output(kept.reset_index(drop=True), "sim_kept", check)
    output(pd.DataFrame(collapse(kept)), "sim_summary", check)
    print("verified", len(z), "points", int((kept.step == 0).sum()), "timeouts")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=20)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not args.check:
        run(args.workers)
    analyze(args.check)
