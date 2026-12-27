"""Replay a fixed subset via the main driver and independently verify RMS matching."""

import decomp
import numpy as np
import pandas as pd
from scipy.special import expit

from decomp import HERE, MODES, db, run, sim_data


def verify():
    saved = pd.read_csv(HERE / "decomp_runs.csv", keep_default_na=False)
    jobs = [(w, 1000) for w in sim_data.WORLDS] + [("rare", 1002)]
    worst = 0.
    for w, r in jobs:
        x, y, _, _, _, folds, seed = sim_data.draw(w, r, 128, 12)
        xt, p = sim_data.draw(w, 3000, 128, 12)[2:4]
        _, z = decomp.fit((w,r))
        main, _ = run.fit_all(x, y, xt, folds, seed, False, True)
        for i, key in enumerate(MODES[:-1]):
            np.testing.assert_array_equal(main[key], z[i])
        target = saved.loc[(saved.world==w) & (saved.r==r) & (saved.panel=="all")]
        loss = np.mean(np.logaddexp(0.,z)-p*z,axis=1)
        np.testing.assert_allclose(target.loss,loss,atol=2.e-15,rtol=0.)
        if not folds:
            np.testing.assert_array_equal(z[0],z[3])
            continue
        # Obtain RMS via differences of fitted Train logits, not update_norms_.
        reference = db.DirectionBoost(seed=seed+3*8192).fit(x,y)
        trajectory = reference.predict_prefixes(x, range(65))
        train = trajectory[:,16].copy()
        test = reference.predict_prefixes(xt,[16]).ravel()
        for t in range(17,65):
            step = trajectory[:,t]-trajectory[:,t-1]
            tree = db.fit_tree(x,expit(train)-y,np.full(128,.25),np.empty((128,0)),strength=0.)
            raw = tree.predict(x)
            rate = np.linalg.norm(step)/np.linalg.norm(raw)
            assert 0 < rate <= 1
            train += rate*raw
            test += rate*tree.predict(xt)
        worst = max(worst, np.max(abs(test-z[3])))
    print("Matched RMS alternative replay",len(jobs),"max absolute logit difference",worst)
    assert worst < 2.e-12


if __name__ == "__main__":
    verify()
