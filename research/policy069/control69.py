"""One-model exact conditional risks on new simulated responses."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import inject69 as inj
import numpy as np
import pandas as pd
from analysis69 import HERE, compare, output
from budget69 import fit, warm
from pilot69 import loss

from boostpaths.blend_components import term


def cases(stream, repeats):
    for task, x in inj.tables():
        for r in range(repeats):
            for balanced in (True, False):
                h = inj.make(task, x, r, stream, balanced=balanced)
                for law in inj.LAWS:
                    for b in (128, 64):
                        yield (task, law, r, int(balanced), b, h.pair, h.split(b, law))


def alternatives(model, x, y, test):
    """Hold the entire base and nominated pair fixed. No price comparison."""
    decision = model.decision_
    off = model.base_margin(test)
    obj = model.target_
    if obj is None and decision.pair is not None:
        obj = term(x, y, decision.pair)
    assert (decision.pair is None) == (obj is None)
    force = obj.margin(test) if obj is not None else np.zeros(len(test))
    return off, off + force, off + decision.weight("smooth") * force


def one(case):
    task, law, r, balanced, b, pair, batch = case
    x, y, test, p, folds, seed = batch
    model = fit("Probe", x, y, folds, seed)
    decision = model.decision_
    z = model.decision_function(test)
    off, force, smooth = alternatives(model, x, y, test)
    assert not model.fallback_
    np.testing.assert_allclose(
        z, off + decision.weight("soft") * (force - off), rtol=0, atol=1.0e-13
    )
    zero, full = loss(p, off), loss(p, force)
    selected = decision.pair
    return {
        "task": task,
        "law": law,
        "repeat": r,
        "balanced": balanced,
        "B": b,
        "p": x.shape[1],
        "seed": seed,
        "hit": int(selected == pair),
        "matched": decision.support,
        "candidate": int(selected is not None),
        "active": int(model.replay_),
        "weight": model.target_weight_,
        "score": sum(decision.scores),
        "V": sum(decision.radii),
        "Probe": loss(p, z),
        "Off": zero,
        "Force": full,
        "Smooth": loss(p, smooth),
        "oracle": min(zero, full),
        "binary": full if model.replay_ else zero,
    }


def summarize(data):
    for law, f0 in [*data.groupby("law"), ("all", data)]:
        for b in (0, 64, 128):
            f = f0[f0.B == b] if b else f0
            for balance in (-1, 0, 1):
                g = f if balance < 0 else f[f.balanced == balance]
                used = g.active.eq(1)
                good = g.Force < g.Off - 1.0e-12
                win = g.Probe < g.Off - 1.0e-12
                q = g.groupby("task")[
                    ["Probe", "Force", "Off", "Smooth", "oracle", "binary"]
                ].mean()
                for other in ("Off", "Smooth", "Force", "oracle", "binary"):
                    yield {
                        "law": law,
                        "B": b,
                        "balanced": balance,
                        "other": other,
                        "splits": len(g),
                        "hits": g.hit.sum(),
                        "active": used.sum(),
                        "true_active": g.loc[used, "hit"].sum(),
                        "possible": good.sum(),
                        "accepted_good": (used & good).sum(),
                        "helped": win.sum(),
                        "binary_minus_off": (q.binary - q.Off).mean(),
                        **compare(q.Probe, q[other]),
                    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=5)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--rebuild", action="store_true")
    args = cli.parse_args()
    if args.check and not args.rebuild:
        df = pd.read_csv(HERE / "control_rows.csv")
    else:
        with ProcessPoolExecutor(
            args.workers, initializer=warm, initargs=("transfer",)
        ) as pool:
            df = pd.DataFrame(pool.map(one, cases(690202, 6)))
        output(df, "control_rows", args.check)
    assert (
        len(df) == 2160
        and df.groupby(["task", "law", "B", "balanced"]).size().eq(6).all()
    )
    np.testing.assert_allclose(
        df.oracle, np.minimum(df.Off, df.Force), rtol=0, atol=1.0e-14
    )
    assert df.active.eq(df.weight > 0).all()
    output(pd.DataFrame(summarize(df)), "control_summary", args.check)
