"""Independent, disjoint source lists for the joint benchmark of study 143."""
from importlib import import_module

SEEDS = (143011,143012,143013)


def _modules():
    return {k:import_module(f"{__package__}.part_{k}") for k in ("a","b")}


def _registry():
    owners = {}
    seen = set()
    for code,mod in _modules().items():
        names = mod.tasks()
        if not names or not set(mod.categorical_tasks()).issubset(names):
            raise ValueError(f"Invalid panel {code}")
        for task in names:
            if not task or task.casefold() in seen:
                raise ValueError(f"Repeated task name {task!r}")
            seen.add(task.casefold())
            owners[task] = code,mod
    return owners


def tasks():
    return list(_registry())


def part(task):
    return _registry()[task][0]


def categorical_tasks():
    return [t for t,(_,m) in _registry().items() if t in m.categorical_tasks()]


def metadata(task):
    return _registry()[task][1].metadata(task)


def load_design(task,seed):
    if seed not in SEEDS:
        raise ValueError("Unexpected outer seed")
    return _registry()[task][1].load_design(task,seed)
