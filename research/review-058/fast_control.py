"""Post-replication control separating the early rate from negative momentum."""
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from replicate import run, OUT


def main():
    worlds = ("additive","interaction")
    checks = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        frame = pd.concat(pool.map(run, [(w,m) for w in worlds
                                        for m in ("push_mix","fast_mix","late_mix")]))
    for w in worlds:
        group = frame[frame.world==w]
        for k in ("bias33","bias","risk","var","H","W"):
            scores = group.pivot(index="r", columns="mode", values=k)
            for a,b in (("push_mix","fast_mix"),("fast_mix","late_mix")):
                d = scores[a]-scores[b]
                checks.append(dict(world=w,a=a,b=b,measure=k,delta=d.mean(),se=d.sem()))
    table = pd.DataFrame(checks)
    print(table.to_string(index=False))
    table.to_csv(OUT/"fast_control.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
