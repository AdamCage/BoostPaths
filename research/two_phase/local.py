"""Post hoc uncertainty for local changes using the primary ordinary paths."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd

from laws import TASKS, WORLDS, draw, evaluation, weight, conditional
from run import fit_path, write_csv
from summarize import stat, read

HERE = Path(__file__).parent


def run(key):
    k,world,b = key
    te = evaluation("main",k,world)
    rows = []
    for r in range(32*b,32*b+32):
        x,y,seed = draw("main",k,world,128,r)
        path = fit_path(x,y,te.x,k,"plain",seed)[[1,33,65],128:]
        raw = weight(y,k)*conditional(path,te)
        for group,mask in te.groups.items():
            if mask.any():
                v = raw[:,mask].mean(axis=1)
                rows.append(dict(k=k,world=world,r=r,group=group,early=v[1]-v[0],
                                 late=v[2]-v[1],at33=v[1],at65=v[2],risk=raw[2].mean()))
    return pd.DataFrame(rows)


def main():
    ref = read("main").query("mode=='plain'")[["k","world","r","risk"]]
    n = ref.r.max()+1
    assert n%32==0
    with ProcessPoolExecutor(max_workers=10) as pool:
        frame = pd.concat(pool.map(run,product(TASKS,WORLDS,range(n//32))),ignore_index=True)
    check = frame.merge(ref,on=["k","world","r"],how="left",validate="many_to_one")
    np.testing.assert_allclose(check.risk_x,check.risk_y,atol=1.e-10,rtol=0.)
    target = pd.read_csv(HERE/"main_local.csv").query("mode=='plain' and t==65")
    rows = []
    for (k,w),d in frame.groupby(["k","world"]):
        parts = {g:part.set_index("r").sort_index() for g,part in d.groupby("group")}
        for name,part in list(parts.items()):
            val = target[(target.k==k)&(target.world==w)&(target.group==name)].risk.item()
            np.testing.assert_allclose(part.at65.mean(),val,atol=1e-10,rtol=0.)
        for a,b in (("weak","strong"),("outer","inner")):
            if b in parts:
                parts[a+"-"+b] = parts[a][["early","late"]]-parts[b][["early","late"]]
        for name,diff in parts.items():
            for phase in ("early","late"):
                rows.append(dict(k=k,world=w,group=name,phase=phase,**stat(diff[phase])))
    write_csv(pd.DataFrame(rows),"local_effects.csv")
    print(len(check), "local checks against original ordinary fits OK")


if __name__=="__main__":
    main()
