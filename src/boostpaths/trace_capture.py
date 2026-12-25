"""In-memory trace transport for the isolated 055 build. For numerical fixtures only.

The raw event stream includes derivatives, and thus information about each label.
Do not export traces from private datasets.
"""
import ctypes
from dataclasses import dataclass
from numbers import Integral

import numpy as np

HISTORY = ("previous", "zero", "shuffle")


@dataclass(frozen=True)
class Config:
    rounds: int = 6
    seed: int = 51
    penalty: float = .5
    history: str = "previous"
    eta: float = .07
    l2: float = 3.
    leaves: int = 6
    depth: int = 3
    bins: int = 16
    min_data: int = 5
    min_bin: int = 1
    min_hess: float = .1
    min_gain: float = 0.

    def params(self):
        sizes = (self.rounds, self.seed, self.leaves, self.depth, self.bins, self.min_data, self.min_bin)
        if (not all(isinstance(s, Integral) for s in sizes)
                or min(self.rounds, self.min_data, self.min_bin) < 1
                or min(self.bins, self.leaves) < 2 or not 0 <= self.seed < 2**31
                or (self.depth < 1 and self.depth != -1)):
            raise ValueError("Invalid trace dimensions or seed")
        if (not np.isfinite([self.penalty, self.eta, self.l2, self.min_hess, self.min_gain]).all()
                or min(self.penalty, self.l2, self.min_gain) < 0 or min(self.eta, self.min_hess) <= 0
                or self.history not in HISTORY):
            raise ValueError("Unsupported trace profile")
        return dict(
            objective="binary", boost_from_average=True, learning_rate=self.eta,
            lambda_l2=self.l2, max_depth=self.depth, num_leaves=self.leaves, max_bin=self.bins,
            min_data_in_leaf=self.min_data, min_sum_hessian_in_leaf=self.min_hess,
            min_data_in_bin=self.min_bin, min_gain_to_split=self.min_gain, seed=self.seed,
            num_threads=1, force_col_wise=True, deterministic=True, verbosity=-1,
            use_missing=False, zero_as_missing=False, is_enable_sparse=False, enable_bundle=False,
            feature_pre_filter=False, trajectory_penalty=self.penalty,
            trajectory_history=HISTORY.index(self.history),
        )


@dataclass(frozen=True)
class Observation:
    config: Config
    events: bytes
    trees: list[dict]


def has_trace():
    import lightgbm as lgb
    symbol = getattr(lgb.basic._LIB, "LGBM_BoostPathsTraceABI", None)
    return symbol is not None and symbol() == 1


def inputs(X, y):
    x = np.ascontiguousarray(X, dtype=np.float64)
    y = np.asarray(y)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite dense numerical columns")
    if y.shape != (len(x),) or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected binary labels, both classes required")
    if not (x != x[0]).any():
        raise ValueError("At least one varying feature required")
    return x, np.ascontiguousarray(y, dtype=np.int32)


def capture(X, y, config=Config()):
    """Train until limit or first rejected tree. Preserve that last attempted search."""
    import lightgbm as lgb
    if not has_trace():
        raise RuntimeError("Run native/trace_build.py and set PYTHONPATH to outputs/trace-lgb")
    x, y = inputs(X, y)
    lib = lgb.basic._LIB
    start = lib.LGBM_BoostPathsTraceStart
    finish = lib.LGBM_BoostPathsTraceFinish
    start.argtypes = finish.argtypes = []
    start.restype = None
    finish.restype = ctypes.c_char_p
    params = config.params()
    model = lgb.Booster(params=params, train_set=lgb.Dataset(x, y, params=params))
    start()
    try:
        for _ in range(config.rounds):
            if model.update():
                break
    finally:
        events = finish()
    if not events:
        raise RuntimeError("No native trace events")
    return Observation(config, events, model.dump_model()["tree_info"])
