"""244. Single-reference Shapley values of numeric binary tree ensembles.

The game substitutes each column of one reference row independently. Its
output is the additive raw margin, before the sigmoid. In particular these
are not the libraries' training-distribution/path-dependent attributions.
No training or evaluation data are used in tree extraction.
"""
from dataclasses import dataclass
from functools import lru_cache
import json
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

from numba import njit
import numpy as np


@lru_cache(maxsize=8)
def _weights(width):
    # A compatible path can be described as a partial assignment with
    # k included and d-k excluded players. Unassigned players are dummies
    # for the indicator of this path and drop out of the permutation count.
    table = np.zeros((width+1, width+1, 2))
    for d in range(1, width+1):
        for k in range(d):
            w = 1. / (d*comb(d-1, k))
            table[d, k+1, 1] = w
            table[d, k, 0] = -w
    return table


@njit(cache=True)
def _paths(sample, ref, roots, field, payload, left, right, equal_right, weights):
    """Depth-first traversal of only those leaves reachable by hybrid rows."""
    m = len(ref)
    phi = np.zeros((len(sample), m))
    side = np.zeros(m, np.int8)  # 0 free, -1 from reference, +1 from sample
    fixed = np.empty(m, np.int64)
    pending = np.empty(m, np.int64)
    base = 0.
    for root in roots:
        node = root
        while field[node] >= 0:
            v, cut = ref[field[node]], payload[node]
            take_right = v >= cut if equal_right else v > cut
            node = right[node] if take_right else left[node]
        origin = payload[node]
        base += origin
        if node == root:
            continue
        for i in range(len(sample)):
            node, d, k = root, 0, 0
            while True:
                while field[node] >= 0:
                    j, cut = field[node], payload[node]
                    a = ref[j] >= cut if equal_right else ref[j] > cut
                    b = sample[i, j] >= cut if equal_right else sample[i, j] > cut
                    if a != b and side[j] == 0:
                        # Bind the player once, even if a later cut on the
                        # same field sends it in the opposite direction.
                        fixed[d] = j
                        pending[d] = right[node] if b else left[node]
                        side[j] = -1
                        d += 1
                    take_right = b if side[j] > 0 else a
                    node = right[node] if take_right else left[node]

                delta = payload[node] - origin
                if delta != 0.:
                    pos = delta * weights[d, k, 1]
                    neg = delta * weights[d, k, 0]
                    for r in range(d):
                        j = fixed[r]
                        phi[i, j] += pos if side[j] > 0 else neg
                while d > 0 and side[fixed[d-1]] > 0:
                    d -= 1
                    k -= 1
                    side[fixed[d]] = 0
                if d == 0:
                    break
                side[fixed[d-1]] = 1
                k += 1
                node = pending[d-1]
    return base, phi


@dataclass(frozen=True)
class _Forest:
    width: int
    roots: np.ndarray
    field: np.ndarray
    payload: np.ndarray  # split threshold or leaf value when field == -1
    left: np.ndarray
    right: np.ndarray
    bias: float = 0.
    scale: float = 1.
    float32_input: bool = False
    equal_right: bool = False

    def __call__(self, sample, reference):
        dtype = np.float32 if self.float32_input else np.float64
        x = np.asarray(sample, dtype=dtype, order="C")
        z = np.asarray(reference, dtype=dtype, order="C")
        if (x.ndim != 2 or x.shape[1] != self.width or z.shape != (self.width,)
                or not np.isfinite(x).all() or not np.isfinite(z).all()):
            raise ValueError("Expected a finite sample matrix and one aligned reference vector")
        base, phi = _paths(x, z, self.roots, self.field, self.payload,
                           self.left, self.right, self.equal_right, _weights(self.width))
        return float(self.bias + self.scale*base), self.scale*phi


def _forest(width, sizes, **kwargs):
    """Flat arrays keep the memory linear in nodes even for unbalanced trees."""
    offsets = np.cumsum([0, *sizes], dtype=np.int64)
    n = offsets[-1]
    if not width or n == 0:
        raise ValueError("Expected a fitted ensemble")
    return _Forest(width, offsets[:-1], np.full(n, -1, np.int32), np.empty(n),
                   np.full(n, -1, np.int64), np.full(n, -1, np.int64), **kwargs)


def _catboost(model):
    # The public JSON export retains the float32 borders. Printed descriptions
    # of individual splits can round those borders and are not sufficient.
    with TemporaryDirectory() as folder:
        path = Path(folder) / "model.json"
        model.save_model(str(path), format="json")
        obj = json.loads(path.read_bytes())
    info = obj["features_info"]
    if ("oblivious_trees" not in obj or info.get("categorical_features")
            or info.get("text_features") or info.get("embedding_features")
            or len(model.classes_) != 2):
        raise ValueError("Only numeric binary symmetric CatBoost trees are supported")
    features = {f["feature_index"]: f["flat_feature_index"] for f in info["float_features"]}
    trees = obj["oblivious_trees"]
    scale, bias = obj["scale_and_bias"]
    if len(bias) != 1:
        raise ValueError("Expected one CatBoost margin")
    forest = _forest(len(model.feature_names_), [2*len(t["leaf_values"])-1 for t in trees],
                     bias=float(bias[0]), scale=float(scale), float32_input=True)
    for start, tree in zip(forest.roots, trees, strict=True):
        tests = tree["splits"] or []
        leaves = tree["leaf_values"]
        if len(leaves) != 1 << len(tests):
            raise ValueError("Unexpected leaf layout")
        # Split 0 is the least significant bit of the exported leaf index.
        # Traverse most significant bit first to keep the leaf order intact.
        for level, split in enumerate(reversed(tests)):
            if split["split_type"] != "FloatFeature":
                raise ValueError("Expected a numeric CatBoost split")
            a = start + (1 << level) - 1
            b = a + (1 << level)
            forest.field[a:b] = features[split["float_feature_index"]]
            forest.payload[a:b] = np.float32(split["border"])
        end = start + len(leaves)-1
        forest.left[start:end] = start + 1 + 2*np.arange(len(leaves)-1)
        forest.right[start:end] = forest.left[start:end]+1
        forest.payload[end:end+len(leaves)] = leaves
    return forest


def _lightgbm(model):
    # dump_model() and predict() both honour a fitted best_iteration.
    # The first tree already includes the initial score. All leaf values
    # already include shrinkage, including trees with only a root leaf.
    obj = model.dump_model()
    if (obj["objective"].split()[0] != "binary" or obj["num_tree_per_iteration"] != 1
            or obj["average_output"]):
        raise ValueError("Expected additive binary LightGBM trees")
    trees = obj["tree_info"]
    forest = _forest(model.num_feature(), [2*t["num_leaves"]-1 for t in trees])
    for start, tree in zip(forest.roots, trees, strict=True):
        todo = [(start, tree["tree_structure"])]
        pos = start+1
        while todo:
            i, node = todo.pop()
            if "leaf_value" in node:
                if "leaf_coeff" in node:
                    raise ValueError("Linear leaves are not supported")
                forest.payload[i] = node["leaf_value"]
                continue
            if node["decision_type"] != "<=" or node["missing_type"] == "Zero":
                raise ValueError("Expected numeric LightGBM splits without zero-as-missing")
            forest.field[i] = node["split_feature"]
            forest.payload[i] = node["threshold"]
            forest.left[i], forest.right[i] = pos, pos+1
            todo.append((pos+1, node["right_child"]))
            todo.append((pos, node["left_child"]))
            pos += 2
    return forest


def _xgboost(model):
    # Use the saved model, not display strings or unshrunk base_weights.
    learner = json.loads(model.save_raw(raw_format="json"))["learner"]
    params, booster = learner["learner_model_param"], learner["gradient_booster"]
    if (learner["objective"]["name"] != "binary:logistic" or booster["name"] != "gbtree"
            or int(params["num_target"]) != 1):
        raise ValueError("Expected binary logistic XGBoost gbtree")
    # XGBoost stores the intercept on the probability scale, as a scalar
    # or a length-one vector. Its probability-to-margin code uses float32.
    prob = np.float32(json.loads(params["base_score"])).item()
    if not 0. < prob < 1.:
        raise ValueError("Expected an interior base probability")
    bias = -np.log(np.float32(1.)/np.float32(prob)-np.float32(1.))
    trees = booster["model"]["trees"]
    forest = _forest(int(params["num_feature"]), [len(t["left_children"]) for t in trees],
                     bias=float(bias), float32_input=True, equal_right=True)
    for start, tree in zip(forest.roots, trees, strict=True):
        if any(tree["split_type"]):
            raise ValueError("Categorical XGBoost splits are not supported")
        left, right = np.asarray(tree["left_children"]), np.asarray(tree["right_children"])
        span = slice(start, start+len(left))
        forest.field[span] = np.where(left < 0, -1, tree["split_indices"])
        forest.left[span], forest.right[span] = left+start, right+start
        forest.payload[span] = np.asarray(tree["split_conditions"], dtype=np.float32)
    return forest


def prepare(name, model):
    """Extract once. Return a callable (sample, reference) -> (base_logit, phi).

    Accepts the native numeric binary estimators from the 243 search. Both
    CatBoost and XGBoost quantize inputs to float32. We sum the represented
    tree functions in float64. XGBoost's own float32 accumulation can differ
    slightly, and the residual is never assigned to any feature.
    """
    readers = {"catboost": _catboost, "lightgbm": _lightgbm, "xgboost": _xgboost}
    if name not in readers:
        raise ValueError(f"Unknown control {name!r}")
    return readers[name](model)


def explain(name, model, sample, reference):
    """Single-reference convenience wrapper. Model must be fitted and native."""
    return prepare(name, model)(sample, reference)
