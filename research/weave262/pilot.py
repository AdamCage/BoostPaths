"""Repeat development diagnostics using only training and validation arrays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from boostpaths.crest_paths.model import clusters
from boostpaths.strand_paths.trees import EntityMap
from boostpaths.weave_paths import WeaveBoost, WeavePath
from research.crest260.native import halves
from research.energy255.tables import to_csv
from research.relay259.data import part
from research.weave262 import ledger as l


def job(args):
    task, j, info = args
    x, y, a = part(task, j, 0, info)
    v, z, b = part(task, j, 1, info)
    _, val = halves(v, b)
    groups = clusters(x, a)
    stop = val == j % 2
    results = []
    for kappa, defer, strength, leaf in [(0., False, .2, 3), (0., True, .2, 3), (.45, True, .2, 3),
                                         (1., True, .2, 3), (1., False, .2, 3), (1., True, .4, 1)]:
        predictions, retained = [], []
        for offset, index in enumerate((1, 4, 5)):
            depth, rate, reg = WeaveBoost.settings[index]
            encoder = EntityMap()
            seed = l.SEED+offset
            train = encoder.fit_transform(x, y, info["cats"], groups, seed)
            learner = WeavePath(n_estimators=600, kappa=kappa, defer=defer, strength=strength,
                                min_leaf=leaf, max_depth=depth, learning_rate=rate, l2=reg, random_state=seed)
            learner.fit(train, y, groups=encoder.parents_[:, 0], eval_set=(encoder.transform(v[stop]), z[stop]))
            predictions.append(learner.decision_function(encoder.transform(v[~stop])))
            retained.append(learner.n_estimators_)
        pred = np.array(predictions+[np.mean(predictions, axis=0)])
        loss = np.logaddexp(0., pred*(1.-2.*z[~stop])).mean(axis=1)
        results.append(dict(task=task, fold=j, kappa=kappa, defer=int(defer), strength=strength, leaf=leaf,
                            d8=loss[0], d6=loss[1], d3=loss[2], mean_logit=loss[3], trees=sum(retained)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    meta = json.loads((l.OLD/"protocol.json").read_bytes())["meta"]
    with ProcessPoolExecutor(args.workers) as pool:
        groups = pool.map(job, [(t, j, meta[t][j]) for t, j in l.keys(meta)])
        l.save(l.OUT/"pilot.csv", to_csv([r for g in groups for r in g]))
