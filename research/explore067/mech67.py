"""One-fit component ablations on new simulated histories, study 067."""

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from itertools import product
from pathlib import Path
from unittest.mock import patch

for key in ("NUMBA", "MKL", "OPENBLAS", "OMP", "NUMEXPR", "BLIS"):
    os.environ[key + "_NUM_THREADS"] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "signal066"))
import mech_run as old
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from boostpaths import blendpair as bp

REPS = range(10700, 10828)
LAWS = old.LAWS
SIZES = (64, 128)
RAW = HERE / "mech_rows.csv.gz"
META = HERE / "mech_run.json"
REFS = {
    "Blend": "auto",
    "FinalFresh": "final_fresh",
    "FinalAlways": "final_always",
    "Off": "off",
}
METHODS = [*REFS, "Signal", "Decision", "NoTarget", "Linear"]


def signature():
    files = [
        HERE / "mech_plan.md",
        HERE / "mech67.py",
        HERE.parent / "signal066/mech_run.py",
        HERE.parent / "auto064/signal_run.py",
    ]
    files.extend(
        ROOT / "src" / "boostpaths" / (name + ".py")
        for name in (
            "blendpair",
            "blend_components",
            "signalpair",
            "decisionpair",
            "validated_kernel",
        )
    )
    return {
        f.relative_to(ROOT).as_posix(): hashlib.sha256(
            f.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for f in files
    }


def direct(name, seed):
    if name in REFS:
        return bp.BlendPairBoost(seed=seed, policy=REFS[name])
    return old.model_for(name, seed)


def one(job):
    r, n, law = job
    x, y, test, truth, seed, folds = old.history(job)
    raw = {}
    before = bp.heldout

    def save(*args):
        data = before(*args)
        raw["cv"] = data[:3]
        return data

    with (
        old.shared_within_history(),
        patch.object(bp, "fit_block", old.sp.fit_block),
        patch.object(bp, "heldout", save),
    ):
        model = bp.BlendPairBoost(seed=seed).fit(x, y, folds=folds)
        assert not model.fallback_
        z, change, simple, target = model.predict_components(test).T
        w = model.simple_weight_

        def protect(q):
            return q + w * (simple - q)

        pred = {
            "Signal": z,
            "Linear": z + change,
            "NoTarget": protect(z + change),
            "Blend": protect(z + change + target),
        }

        def margin(cv, coef):
            g = cv[:, :2] @ [1.0 - model.rho_, model.rho_]
            return coef[0] * g + coef[1] * cv[:, 2] + coef[4] + cv[:, 3:] @ coef[2:4]

        for name, policy in (("FinalFresh", "fresh"), ("FinalAlways", "coverage")):
            sub = bp.fit_block(x, y, seed + 24576, policy if model.active_ else "off")
            cv = bp.columns(sub, test, model.constant_logit_)
            pred[name] = protect(margin(cv, model.coef_) + change)
        train, lin, stump = raw["cv"]
        cv0 = train.copy()
        cv0[:, 3:] = 0.0
        coef, weights, ow, _, rho = bp.mix(y, cv0, lin, stump, "off")
        assert rho == model.rho_ and coef[1] == model.coef_[1]
        np.testing.assert_array_equal(weights, model.linear_weights_)
        sub = bp.fit_block(x, y, seed + 24576, "off")
        cv = bp.columns(sub, test, model.constant_logit_)
        u = margin(cv, coef) + change
        if ow > 0.0 and w == 0.0:
            simple = bp.stumps(x, y).margin(test)
        pred["Off"] = u + ow * (simple - u)
        pred["Decision"] = (
            direct("Decision", seed).fit(x, y, folds=folds).decision_function(test)
        )
    assert model.approved_ == frozenset(
        k for k, g in model.gains_.items() if g > np.log(2.0)
    )
    assert bool(model.target_) == (model.target_weight_ > 0.0)
    assert model.replay_ == (model.repeat_count_ > 0)
    if not model.replay_:
        np.testing.assert_array_equal(pred["NoTarget"], pred["FinalFresh"])
    if model.target_ is not None:
        assert model.target_.pair in model.approved_
        assert model.gains_[model.target_.pair] > np.log(24.0)
    else:
        np.testing.assert_array_equal(pred["NoTarget"], pred["Blend"])
    check = r == REPS.start
    err = 0.0
    if check:
        for name in [*REFS, "Signal", "Decision"]:
            fitted = direct(name, seed).fit(x, y, folds=folds)
            expected = fitted.decision_function(test)
            np.testing.assert_allclose(pred[name], expected, atol=1.0e-12, rtol=0.0)
            err = max(err, float(np.max(np.abs(pred[name] - expected))))
            if name == "Blend":
                assert model.repeat_count_ == fitted.repeat_count_
                assert model.target_weight_ == fitted.target_weight_
                assert model.approved_ == fitted.approved_
                assert model.gains_ == fitted.gains_
    scores = {name: old.loss(truth, pred[name], check) for name in METHODS}
    return {
        "repeat": r,
        "B": n,
        "law": law,
        "seed": seed,
        **scores,
        "entropy": old.loss(truth, np.log(truth / (1.0 - truth)), False),
        "nominees": len(model.gains_),
        "approved": len(model.approved_),
        "approved01": int((0, 1) in model.approved_),
        "active": int(model.active_),
        "replays": model.repeat_count_,
        "above24": int(max(model.gains_.values(), default=0.0) > np.log(24.0)),
        "target": int(model.target_ is not None),
        "target01": int(model.target_ is not None and model.target_.pair == (0, 1)),
        "target_weight": model.target_weight_,
        "simple_weight": w,
        "changed": int(not np.array_equal(pred["NoTarget"], pred["FinalFresh"])),
        "api_checks": 6 * int(check),
        "api_max_error": err,
    }


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def main(args):
    info = {"start": now(), "workers": args.workers, "signature": signature()}
    print("start", info["start"], flush=True)
    t0 = time.perf_counter()
    jobs = list(product(REPS, SIZES, LAWS))
    rows = [one(jobs[0])]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(one, jobs[1:]), 2):
            rows.append(row)
            if i % 96 == 0:
                print(now(), i, round(time.perf_counter() - t0, 1), flush=True)
    assert info["signature"] == signature()
    df = pd.DataFrame(rows)
    info.update(
        end=now(),
        seconds=time.perf_counter() - t0,
        conditions=len(df),
        api_checks=int(df.api_checks.sum()),
    )
    if args.replay:
        pd.testing.assert_frame_equal(
            df, pd.read_csv(RAW), check_dtype=False, rtol=0.0, atol=2.0e-10
        )
    else:
        df.to_csv(
            RAW,
            index=False,
            float_format="%.17g",
            compression={"method": "gzip", "mtime": 0},
        )
        META.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print("end", info["end"], len(df), info["api_checks"], df.api_max_error.max())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, choices=range(1, 8), default=7)
    p.add_argument("--replay", action="store_true")
    with threadpool_limits(limits=1):
        main(p.parse_args())
