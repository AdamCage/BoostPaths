"""Custodian of the historically familiar S panel, no model fitting."""
from io import BytesIO
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .adapters import split_valid
from .data import PLAN, SEED, safe_roles, save_roles, seal


def sensors(task):
    """Retain the independent object IDs before 250 shuffles its authenticated rows."""
    from research.common250 import uci
    path = uci._path(task)
    uci._verify(task, path)
    lengths = []
    stack = uci._stack

    def capture(parts):
        lengths.extend(len(x) for x, _, _ in parts)
        return stack(parts)

    with ZipFile(path) as a, patch.object(uci, "_stack", capture):
        x, y, role = uci._READ[task](a)
        if task == "harstairs":
            g = []
            with ZipFile(BytesIO(a.read("UCI HAR Dataset.zip"))) as z:
                for s in ["train", "test"]:
                    base = f"UCI HAR Dataset/{s}/"
                    action = np.loadtxt(z.open(f"{base}y_{s}.txt"))
                    person = np.loadtxt(z.open(f"{base}subject_{s}.txt"), dtype=int)
                    g.extend(person[np.isin(action, [2, 3])])
            group = np.array(g)
        elif task == "rfclutter":
            # Use directory names, verify that each cell has exactly ten observations.
            keys = [p.rsplit("/", 1)[0] for p in sorted(a.namelist()) if p.endswith(".csv")
                    and int(p.split("/")[3][-4:-2]) % 3 != 2]
            _, group, counts = np.unique(keys, return_inverse=True, return_counts=True)
            if set(counts) != {10}:
                raise ValueError("Invalid grid")
        else:
            group = np.repeat(np.arange(len(lengths)), lengths)
    # Pass group as the unexamined response of the very same deduplication/permutation.
    # No random alignment assumptions, verify against the regular response path.
    xx, g, phase = uci._finish(task, x, group, role)
    x, y, *parts = uci.load(task, 0)
    if not np.array_equal(xx, x) or not all((phase[r, 0] == j).all() for j, r in enumerate(parts)):
        raise ValueError("Misaligned measurements")
    return dict(x=x, y=y, group=g, parts=parts, cats=[])


def examples(task):
    from research.common250 import extra
    if task not in extra.TASKS:
        yield sensors(task)
        return
    x, y, *parts = extra.load(task, 0)
    if task == "appfee":
        # Price at the snapshot. Installs, reviews and rating are plausible consequences.
        x = np.column_stack((x[:, 2], x[:, 4], np.argmax(x[:, 5:], axis=1)))
        g = np.unique(x.astype("<f4"), axis=0, return_inverse=True)[1].ravel()
        outer = StratifiedGroupKFold(3, shuffle=True, random_state=SEED)
        for j, (pool, test) in enumerate(outer.split(x, y, g)):
            inner = StratifiedGroupKFold(5, shuffle=True, random_state=SEED+j+1)
            t, v = next(inner.split(x[pool], y[pool], g[pool]))
            yield dict(x=x, y=y, group=g, parts=[pool[t], pool[v], test], cats=[2],
                       fields=["size", "update", "category"])
    elif task == "consolejp":
        # The predefined one-hot blocks include an implicit 'other' publisher.
        cols = np.array(extra.FIELD_GROUPS[task])
        def recover(i):
            block = x[:, cols == i]
            return np.where(block.sum(axis=1), 1 + np.argmax(block, axis=1), 0)
        x = np.column_stack((x[:, 0], recover(1), recover(2), recover(3)))
        g = np.unique(x, axis=0, return_inverse=True)[1].ravel()
        yield dict(x=x, y=y, group=g, time=x[:, 0].astype(int), parts=parts, cats=[1, 2, 3],
                   fields=["year", "platform", "genre", "publisher"])
    else:
        z = x[:, :3 if task == "metglass" else 4]
        g = np.unique(z, axis=0, return_inverse=True)[1].ravel()
        yield dict(x=x, y=y, group=g, parts=parts, cats=[])


def build():
    for task in PLAN["S"]["250"]:
        for fold, args in enumerate(examples(task)):
            train, val, test = args["parts"]
            g = args["group"]
            time = args.get("time")
            data = dict(g=g[val])
            if time is not None:
                data["time"] = time[val]
            a, b = split_valid(data, PLAN["seed"]+fold)
            roles = [train, val[a], val[b], test]
            safe_roles([g[r] for r in roles], [time[r] for r in roles] if time is not None else None)
            ids = np.unique(args["x"].astype("<f4"), axis=0, return_inverse=True)[1].ravel()
            safe_roles([ids[r] for r in roles])
            meta = save_roles("S", task, fold, **args)
            print(task, fold, meta["n"], meta["groups"])
            yield meta


if __name__ == "__main__":
    seal("S", list(build()))
