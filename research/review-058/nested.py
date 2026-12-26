"""Transfer the refresh ablation to both label budgets of the old pilot."""
import csv
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from boostpaths import label_budget as budget, noise_tree as nt
from refresh import STEPS, study

OUT = Path(__file__).with_name("nested.csv")


def main():
    rows = []
    for i, (panel, task, x, y) in enumerate(budget.panels()):
        if len(y) < 640:
            continue
        offset = i if panel == 28 else i-22
        for r in range(6):
            seed = 8540000 + 100000 * int(panel == 33) + 100 * offset + 10 * r
            tr, te = next(StratifiedShuffleSplit(1, train_size=512, random_state=seed).split(x, y))
            sub, _ = next(StratifiedShuffleSplit(1, train_size=128, random_state=seed+1)
                          .split(x[tr], y[tr]))
            assert not np.intersect1d(tr, te).size
            for train in (tr[sub], tr):
                prep = nt.prepare(x[train], x[te])
                logs = study(prep, y[train], y[te], 500+6*i+r)
                for t, step in enumerate(STEPS):
                    rows.append(dict(panel=panel, task=task, repeat=r, n=len(train), step=step,
                                     **{k: v[t] for k, v in logs.items()}))
    assert len(rows) == 22*6*2*len(STEPS)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for step in STEPS:
        print("step", step)
        for left, right in (("Lf", "L"), ("Qf", "Q"), ("L", "I"), ("Lf", "E"), ("Lf", "G")):
            d = np.array([r[left]-r[right] for r in rows if r["step"] == step]).reshape(22, 6, 2).mean(1)
            interaction = d[:, 0]-d[:, 1]
            print(left, right, d.mean(0), "interaction", interaction.mean(),
                  "negative", (interaction < 0).sum(), "sd", interaction.std(ddof=1))


if __name__ == "__main__":
    main()
