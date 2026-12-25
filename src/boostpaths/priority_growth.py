"""027. Pair the history-minus-zero contrast under two growth queues."""
from itertools import product

import numpy as np

from . import worlds
from .priority import MODES, fit
from .priority_study import evaluate, execute, primary_interval

BUDGETS = (4, 8, 16)
GROWTH = ("leaf", "depth")


def interaction(values, baseline="zero"):
    """Negative means history is more favourable under leaf-wise growth."""
    leaf = values["leaf", "history"] - values["leaf", baseline]
    depth = values["depth", "history"] - values["depth", baseline]
    return leaf, depth, leaf - depth


def run_one(task):
    source, repeat, seed = task
    identity = dict(source=source, repeat=repeat, seed=seed)
    train = worlds.generate(source, 550, seed)
    test = worlds.generate(source, 2048, seed+1)
    metrics, predictions, effects = [], [], []
    for leaves in BUDGETS:
        losses = {}
        for growth, mode in product(GROWTH, MODES):
            lam = 0. if mode == "standard" else .5
            model = fit(train.X, train.y, growth=growth, mode=mode, seed=seed+2, leaves=leaves,
                        lam=lam)
            row, pred = evaluate(model, train.X, train.y, test.X, test.y, test.p)
            metrics.append(dict(identity, leaves=leaves, growth=growth, mode=mode, lam=lam,
                                column=len(predictions), **row))
            predictions.append(pred)
            losses[growth, mode] = row["expected"]
        for baseline in ("zero", "standard", "shuffle"):
            leaf, depth, contrast = interaction(losses, baseline)
            effects.append(dict(identity, leaves=leaves, baseline=baseline, leaf=leaf,
                                depth=depth, interaction=contrast))
    return dict(metrics=metrics, interactions=effects), np.array(predictions)


def summarize(tables):
    primary = [s for s in tables["interactions"] if s["leaves"] == 8 and s["baseline"] == "zero"]
    effects = [[s["interaction"] for s in primary if s["source"] == world]
               for world in worlds.WORLDS]
    report = dict(primary=primary_interval(effects, 27), fits=len(tables["metrics"]))
    for budget in BUDGETS:
        contrasts = {}
        for base in ("zero", "standard", "shuffle"):
            rows = [s for s in tables["interactions"]
                    if s["leaves"] == budget and s["baseline"] == base]
            contrasts[base] = {k: float(np.mean([s[k] for s in rows]))
                               for k in ("leaf", "depth", "interaction")}
        group = dict(history_minus=contrasts)
        for growth, mode in product(GROWTH, MODES):
            rows = [s for s in tables["metrics"] if s["leaves"] == budget
                    and s["growth"] == growth and s["mode"] == mode]
            group.setdefault(growth, {})[mode] = {
                k: float(np.mean([s[k] for s in rows]))
                for k in ("expected", "test", "train", "leaves_per_tree", "mean_max_depth",
                          "curvature")}
        report[str(budget)] = group
    return report


if __name__ == "__main__":
    execute(27, run_one, summarize)
