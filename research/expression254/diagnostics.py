"""Post-selection recovery of *known* predicates. No calls from fitting."""
import numpy as np
from numba import njit

from boostpaths.expression_paths.grammar import Expression, evaluate, scalar


@njit(cache=True)
def _hits(keys, count, target):
    """Bit flags for equal field sets and equal canonical keys, before/after screening."""
    flags = 0
    for i, key in enumerate(keys):
        equal = key[0] == target[0]
        same = True
        # Operands are distinct and padded on the right with -1.
        for j in range(1, 5):
            if key[j] != target[j]:
                equal = False
                if key[j] < 0 or target[j] < 0:
                    same = False
                    break
                if not (key[j] == target[1] or key[j] == target[2]
                        or key[j] == target[3] or key[j] == target[4]):
                    same = False
                    break
        if same:
            flags |= 1
            if i < count:
                flags |= 2
            if equal:
                flags |= 4
                if i < count:
                    return 15
    return flags


@njit(cache=True)
def _paths(X, truth, trees, roots, tol, positive):
    """Count truth × actual branch only on rows reaching each node."""
    counts = np.zeros((len(trees), 4), dtype=np.int64)
    for x, target in zip(X, truth):
        for offset in roots:
            j = offset
            while trees[j, 0] >= 0:
                v = trees[j]
                key = (int(v[0]), int(v[1]), int(v[2]), int(v[3]), int(v[4]))
                value = scalar(key, x, x, tol, positive)
                right = int(value > v[5]) if np.isfinite(value) else int(v[6])
                counts[j, 2*int(target)+right] += 1
                j = offset+int(v[9+right])
    return counts


def _best(model, X, truth):
    a, b, c, d = _paths(X, truth, model.trees_, model.roots_, model.tol_, model.positive).T
    n = a+b+c+d
    valid = np.flatnonzero((n*5 >= len(X)) & (np.minimum(a+b, c+d) >= 5)
                           & (np.minimum(a+c, b+d) >= 5))
    if not len(valid):
        return dict(similarity=None, agreement=None, coverage=None, best_rule=None,
                    best_tree=None, best_node=None)
    i = valid
    ba = .5*(a[i]/(a[i]+b[i]) + d[i]/(c[i]+d[i]))
    score = np.maximum(ba, 1.-ba)
    k = np.lexsort((i, -n[i], -score))[0]
    j = i[k]
    t = np.searchsorted(model.roots_, j, side="right")-1
    v = model.trees_[j]
    rule = f"{Expression.from_key(v)} > {v[5]} missing={'R' if v[6] else 'L'}"
    return dict(similarity=float(score[k]), agreement=float(max(a[j]+d[j], b[j]+c[j])/n[j]),
                coverage=float(n[j]/len(X)), best_rule=rule, best_tree=int(t),
                best_node=int(j-model.roots_[t]))


def diagnostics(model, dataset):
    """One result per ground-truth cut. Works on the raw synthetic table only."""
    if not dataset.truth:
        return []
    X = dataset.test.X
    if (model.separate_ or model.n_features_in_ != X.shape[1] or not model.log_candidates
            or not hasattr(model, "logs_")):
        raise ValueError("Expected the fitted, logged model on original synthetic columns")
    roots = model.roots_
    tree = model.trees_
    kept = model.logs_[:len(roots)]
    accepted = tree[tree[:, 0] >= 0, :5].astype(np.int64)
    result = []
    for target, ((op, fields), cut) in enumerate(zip(dataset.truth, dataset.thresholds, strict=True)):
        expr = Expression(op, fields)
        key = expr.key
        # Every training opportunity calls axis search before evaluating arithmetic.
        flags = 15 if op == "axis" and any(kept) else 0
        for log in kept:
            if flags == 15:
                break
            for keys, count in log.values():
                flags |= _hits(keys, count, key)
                if flags == 15:
                    break
        wins = _hits(accepted, len(accepted), key)
        segment = dataset.segment
        root_hits = child_hits = None
        if segment is not None:
            actual = tree[roots]
            good = roots[(actual[:, 0] == 0) & (actual[:, 1] == segment)
                         & (actual[:, 5] >= 0.) & (actual[:, 5] < 1.)]
            root_hits = float(len(good)/len(roots))
            if len(good):
                children = good+tree[good, 9+target].astype(np.int64)
                child_hits = float(np.mean((tree[children, :5] == key).all(axis=1)))
        rows = X if segment is None else X[X[:, segment] == target]
        # The true stress law divides by every finite nonzero denominator.
        truth = evaluate(expr, rows, np.zeros(X.shape[1])) > cut
        result.append(dict(
            target=target, truth=str(expr), true_cut=cut,
            fields_proposed=int(bool(flags & 1)), fields_screened=int(bool(flags & 2)),
            fields_won=int(bool(wins & 1)), proposed=int(bool(flags & 4)),
            screened=int(bool(flags & 8)), won=int(bool(wins & 4)),
            root_hits=root_hits, child_hits=child_hits, **_best(model, rows, truth)))
    return result
