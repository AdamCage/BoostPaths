"""Additional descriptive contrasts on archived results. No refits."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

OUT = Path(__file__).parent
m = pd.read_csv(OUT/"mixture_tasks.csv")
meta = pd.read_csv("research/development-registry.csv")
s = m.merge(meta[meta.kind.str.startswith("uci-")][["task", "kind", "family_id"]], validate="1:1")
assert len(s) == 42
print("Unique provenance ids", s.family_id.nunique())
rows = []
for subset, frame in [("all", s), ("028", s[s.panel == 28]), ("033", s[s.panel == 33]),
                      ("observed", s[s.kind == "uci-observed"])]:
    ids = np.random.default_rng(81571).integers(len(frame), size=(20000, len(frame)))
    for a, b in [("hard", "cv"), ("hard", "cal"), ("cv", "cal"), ("cal", "full"),
                 ("local", "amp"), ("local", "soft"), ("local", "cal")]:
        d = frame["std_"+a]-frame["std_"+b]
        lo, hi = np.quantile(d.to_numpy()[ids].mean(1), [.025, .975])
        loo = (d.sum()-d)/(len(d)-1)
        rows.append(dict(subset=subset, left=a, right=b, n=len(d), delta=d.mean(), low=lo, high=hi,
                         wins=(d < -1e-12).sum(), ties=(d.abs() <= 1e-12).sum(),
                         worst=frame.loc[d.idxmax(),"task"], worst_d=d.max(),
                         best=frame.loc[d.idxmin(),"task"], best_d=d.min(),
                         loo_min=loo.min(), loo_max=loo.max()))
p = pd.DataFrame(rows)
p.to_csv(OUT/"extra_effects.csv", index=False, lineterminator="\n")
print(p.round(6).to_string(index=False))
data = pd.read_csv(OUT/"stress_runs.csv", keep_default_na=False)
rows = []
for w, g in data.groupby("world"):
    a = g.sort_values("r")
    for x, y in (("group_loss", "cat"), ("group_energy", "cat"), ("group_loss", "constant")):
        d = a[x]-a[y]
        h = t.ppf(.975, len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        rows.append(dict(world=w, left=x, right=y, delta=d.mean(), low=d.mean()-h, high=d.mean()+h))
p = pd.DataFrame(rows)
p.to_csv(OUT/"stress_extra.csv", index=False, lineterminator="\n")
print(p.round(6).to_string(index=False))
