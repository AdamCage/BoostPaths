"""First eight unseen rows, first prespecified training history. Truth is for auditing only."""
from boostpaths.local_prefix import LocalPrefixBoost
from assessment import draw, panel, save
import numpy as np
import pandas as pd


def example():
    x, y, seed = draw("main", 1, "contrast", 0, 128)
    model = LocalPrefixBoost(k=1, seed=seed, shrink=.15).fit(x, y)
    te = panel("main", 1, "contrast")
    x_new = te.x[:8]
    prediction, tau = model.predict_with_transition(x_new)
    curves = model.risk_curve(x_new)
    common = model.global_transition_
    # Everything below is diagnostic. The regression target is only known in simulation.
    from boostpaths.local_phase import _path
    pilot = _path(x_new, model.trees_, 1, model.initial_)[:, :, 0]
    loss = (pilot-te.target[:8, 0])**2 / y.var(ddof=1)
    oracle = model.grid_[loss[model.grid_].argmin(axis=0)]
    return pd.DataFrame(dict(row=np.arange(8), global_tau=common, tau=tau, prediction=prediction,
                             estimated_gain_33_37=(curves[:, 9]-curves[:, 10])/y.var(ddof=1),
                             actual_gain_33_37=loss[33]-loss[37], oracle_tau=oracle,
                             regret_hard=loss[tau, np.arange(8)]-loss[oracle, np.arange(8)]))


if __name__ == "__main__":
    result = example()
    print(result.round(5).to_string(index=False))
    save(result, "example.csv")
