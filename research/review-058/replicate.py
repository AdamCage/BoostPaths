"""Fresh histories only for the final three-class pilot. See replication-design.md."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from phases import fit, truth, loss

R = 96
OUT = Path(__file__).parent
TEST_X = np.random.default_rng(732171).normal(size=(2048, 8))
MODES = ("plain", "late_zero", "late_mix", "push_mix")


def run(args):
    world, mode = args
    p = truth(TEST_X, world)
    entropy = -(p*np.log(p)).sum(1).mean()
    z, stats = [], []
    for r in range(R):
        rng = np.random.default_rng([732172, r])
        x = rng.normal(size=(128, 8))
        y = (rng.random((128, 1)) > truth(x, world).cumsum(axis=1)).sum(axis=1)
        out, phases = fit(x, np.eye(3)[y], TEST_X, p, mode, r+1000)
        z.append(out[[3,5]])
        stats.append(phases)
    z = np.stack(z)
    stats = np.stack(stats)
    risk = loss(z, p)
    bias = loss(z.mean(axis=0), p)-entropy
    variance = risk.mean(axis=0)-bias-entropy
    loo_mean = (z.sum(axis=0)-z)/(R-1)
    loo_bias = loss(loo_mean, p)-entropy
    loo_var = (risk.sum(axis=0)-risk)/(R-1)-loo_bias-entropy
    # Jackknife pseudovalues. Keep full-sample mean as point estimate.
    def pseudo(point, loo):
        return point+(R-1)*(loo.mean(axis=0)-loo)
    frame = pd.DataFrame(dict(world=world, mode=mode, r=np.arange(R),
                              risk33=risk[:,0], risk=risk[:,1], H=stats[:,1,0],
                              W=stats[:,1,2], S=stats[:,1,3], WS=stats[:,1,5],
                              bias33=pseudo(bias, loo_bias)[:,0], bias=pseudo(bias, loo_bias)[:,1],
                              var=pseudo(variance, loo_var)[:,1]))
    np.testing.assert_allclose(frame.risk.mean(), entropy+frame.bias.mean()+frame["var"].mean())
    return frame


def main():
    with ProcessPoolExecutor(max_workers=8) as pool:
        frame = pd.concat(pool.map(run, [(w,m) for w in ("additive","interaction") for m in MODES]))
    rows = []
    for world, df in frame.groupby("world"):
        by = {m: data.set_index("r").drop(columns=["world","mode"]) for m,data in df.groupby("mode")}
        for m in ("late_zero", "late_mix"):
            np.testing.assert_array_equal(by["plain"].risk33, by[m].risk33)
        for a,b in (("late_mix","plain"),("late_mix","late_zero"),("late_mix","stop33"),
                    ("push_mix","late_mix")):
            x = by[a]
            if b == "stop33":
                x = x[["risk"]]
                y = by["plain"][["risk33"]].rename(columns={"risk33":"risk"})
            else:
                y = by[b]
            for k in x:
                d=x[k]-y[k]
                row=dict(world=world,a=a,b=b,measure=k,left=x[k].mean(),right=y[k].mean(),
                         delta=d.mean(),se=d.sem())
                rows.append(row)
                if k in ("risk","H","W","var","bias33","bias"):
                    print(world,a,b,k, *(round(row[c],6) for c in ("left","right","delta","se")))
    pd.DataFrame(rows).to_csv(OUT/"replication.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
