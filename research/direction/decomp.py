"""Fit the planned fixed-panel diagnostic. No external data or calibrated model."""

import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import expit

import run
import sim_data
from boostpaths import direction as db


HERE = Path(__file__).parent.resolve()
R = range(1000,1064)
MODES = ("direction", "zero", "shuffle", "matched")


def matched(x, y, xt, reference):
    """Fit on own residuals. Use only the reference Train step RMS, never Test."""
    z = np.full(len(x), reference.initial_)
    test = np.full(len(xt), reference.initial_)
    h, f = np.full(len(x), .25), np.empty((len(x), 0))
    rates, errors, diffs = [], [], []
    capped, zero = 0, 0
    for t, target in enumerate(reference.update_norms_):
        tree = db.fit_tree(x, expit(z)-y, h, f, reference.beta, 0.,
                           reference.min_leaf, reference.depth)
        raw = tree.predict(x)
        rms = np.sqrt(np.mean(raw**2))
        if t < 16:
            assert tree.splits == reference.trees_[t].splits
            rate = reference.rate_
        elif not rms:
            zero += 1
            rate = 0.
        else:
            capped += int(target > rms)
            rate = min(target/rms, 1.)
        updated = z + rate*raw
        loss_change = (np.logaddexp(0., updated)-np.logaddexp(0., z)-y*(updated-z)).mean()
        assert loss_change <= 1.e-11
        z = updated
        test += rate * tree.predict(xt)
        errors.append(abs(rate*rms - target))
        if t >= 16:
            rates.append(rate)
            diffs.append(int(tree.splits != reference.trees_[t].splits))
    return test, dict(capped=capped, zero_steps=zero, max_error=max(errors, default=0.),
                      rate_sum=sum(rates), changed=sum(diffs), post_steps=len(rates))


def fit(job):
    world, r = job
    x, y, _, _, _, folds, seed = sim_data.draw(world, r, 128, 12)
    xt = sim_data.draw(world, 3000, 128, 12)[2]
    seed += 3*8192
    log = dict(world=world, r=r, fit_seed=seed, events=int(y.sum()), fallback=int(not folds),
               capped=0, zero_steps=0, max_error=0., rate_sum=0., changed=0, post_steps=0)
    if not folds:
        return log, np.full((len(MODES), len(xt)), np.log((y.sum()+.5)/(len(y)-y.sum()+.5)))
    f = db.pilot_factor(x, y, seed)
    models = [run.profile(x, y, xt, seed, m, f) for m in MODES[:-1]]
    for model in models:
        assert max(np.diff(model.train_loss_), default=0.) <= 1.e-11
        assert [t.splits for t in model.trees_[:16]] == [t.splits for t in models[0].trees_[:16]]
    scores = [m.decision_function(xt) for m in models]
    z, stats = matched(x, y, xt, models[0])
    log.update(stats)
    return log, np.stack([*scores, z])


def terms(world, panel, prob, scores):
    """Return one line per model x training history. LOO values drop the same r."""
    n = len(scores)
    p = prob[None, None, :]
    assert scores.shape == (len(R), len(MODES), len(prob)) and np.isfinite(scores).all()
    entropy = -(prob*np.log(prob)+(1-prob)*np.log1p(-prob)).mean()
    loss = (np.logaddexp(0., scores) - p*scores).mean(axis=-1)
    z = scores.mean(axis=0, keepdims=True)
    z_loo = (scores.sum(axis=0, keepdims=True)-scores)/(n-1)
    bias = (np.logaddexp(0., z)-p*z).mean(axis=-1) - entropy
    bias_loo = (np.logaddexp(0., z_loo)-p*z_loo).mean(axis=-1) - entropy
    gap = loss.mean(axis=0, keepdims=True) - bias - entropy
    loss_loo = (loss.sum(axis=0, keepdims=True)-loss)/(n-1)
    gap_loo = loss_loo-bias_loo-entropy
    assert min(bias.min(), gap.min(), bias_loo.min(), gap_loo.min()) >= -1e-12
    prob_error = (expit(scores)-p).mean(axis=-1)
    var = ((scores-z)**2).mean(axis=-1)
    for i, r in enumerate(R):
        for j, mode in enumerate(MODES):
            yield dict(world=world, panel=panel, n_eval=len(prob), p_true=prob.mean(), r=r,
                       mode=mode, entropy=entropy, loss=loss[i,j], bias=bias[0,j], gap=gap[0,j],
                       prob_error=prob_error[i,j], variance=var[i,j],
                       loss_loo=loss_loo[i,j], bias_loo=bias_loo[i,j], gap_loo=gap_loo[i,j])


def inputs():
    files = [HERE/name for name in ("decomp.py", "decomp_design.md", "run.py", "sim_data.py")]
    files.extend([Path(db.__file__), Path(db.__file__).with_name("direction_kernel.py"),
                  Path(db.__file__).with_name("direction_calibration.py")])
    return {f.name: sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in files}


def study():
    t0 = time.perf_counter()
    digests = inputs()
    rows, details = [], []
    with ProcessPoolExecutor(2) as pool:
        for world in sim_data.WORLDS:
            outputs = list(pool.map(fit, [(world, r) for r in R]))
            details.extend(a for a, _ in outputs)
            scores = np.stack([z for _, z in outputs])
            _, _, _, prob, group, _, _ = sim_data.draw(world, 3000, 128, 12)
            rows.extend(terms(world, "all", prob, scores))
            if world == "rare":
                for label, mask in (("rare_group", group), ("others", ~group)):
                    rows.extend(terms(world, label, prob[mask], scores[:, :, mask]))
            print(world, len(outputs), "seconds so far", round(time.perf_counter()-t0, 2), flush=True)
    assert inputs() == digests
    for file, records in (("runs", rows), ("training", details)):
        pd.DataFrame(records).to_csv(HERE / f"decomp_{file}.csv", index=False, lineterminator="\n")
    (HERE/"decomp_inputs.json").write_text(json.dumps(digests, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    study()
