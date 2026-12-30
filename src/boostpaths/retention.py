"""Training-only feature agreement and exact marginal smoothing of tree tables."""

import numpy as np

from .direction_kernel import njit


@njit(cache=True)
def marginal_table(values, columns, cuts, reference, keep):
    """Average independent column replacements, tying repeated tests of one column."""
    out = values.copy()
    d = len(columns)
    # The largest address space has 256 cells. Each source column is
    # marginalized once, over its empirical joint distribution of test bits.
    freq = np.zeros(len(out), dtype=np.int64)
    states = np.empty(len(out), dtype=np.int64)
    for i in range(d):
        c = columns[i]
        if keep[c] >= 1.:
            continue
        if any_before(columns, i):
            continue
        mask = 0
        for bit in range(i, d):
            if columns[bit] == c:
                mask |= 1 << bit
        count = 0
        for row in range(len(reference)):
            key = 0
            for bit in range(i, d):
                if columns[bit] == c and reference[row, c] > cuts[bit]:
                    key |= 1 << bit
            if freq[key] == 0:
                states[count] = key
                count += 1
            freq[key] += 1
        for base in range(len(out)):
            if (base & mask) != 0:
                continue
            avg = 0.
            for j in range(count):
                key = states[j]
                avg += freq[key]*out[base | key]
            avg /= len(reference)
            subset = mask
            while True:
                k = base | subset
                out[k] += (1-keep[c])*(avg-out[k])
                if subset == 0:
                    break
                subset = (subset-1) & mask
        for j in range(count):
            freq[states[j]] = 0
    return out


@njit(cache=True)
def any_before(columns, i):
    for j in range(i):
        if columns[j] == columns[i]:
            return True
    return False


def agreement(paths, rows):
    """Use equal votes across standardized paths, independently of selection weights."""
    terms = []
    for path in paths:
        _, values = path.explain(rows, reference=path.center_)
        # Center over query rows. Additive reference offsets are not signals.
        values -= values.mean(axis=0)
        norm = np.sqrt(np.mean(np.sum(values**2, axis=1)))
        if norm > 1e-12:
            terms.append(values/norm)
    if not terms:
        return np.ones(rows.shape[1]), np.zeros(rows.shape[1])
    stack = np.stack(terms)
    signal = np.mean(stack.mean(axis=0)**2, axis=0)
    total = np.mean(stack**2, axis=(0, 1))
    score = np.divide(signal, total, out=np.ones_like(signal), where=total > 1e-16)
    return np.clip(score, 0., 1.), signal


def retention(score, signal, strength, power=0.):
    """Attenuate disagreement and optionally low consensus amplitude."""
    scatter = (1-score)/np.maximum(.05, score)
    floor = np.sqrt(signal.mean())
    amount = floor/np.maximum(np.sqrt(signal), max(1e-12, .05*floor))
    return 1/(1+strength*scatter+power*amount)


def select_rows(x):
    """A fixed-size, label-free design. All training rows for small data."""
    if len(x) <= 256:
        return x
    idx = np.random.default_rng(97041).choice(len(x), 256, replace=False)
    return np.ascontiguousarray(x[idx])


def smooth(paths, rows, keep):
    """Smooth tree tables exactly and center the change over training inputs.

    Other corrections remain intact. Each path is modified in place.
    """
    for path in paths:
        delta = 0.
        for step in path.steps_:
            tree = step.tree
            old = tree.predict(rows)
            tree.values = marginal_table(tree.values, tree.columns, tree.cuts, rows, keep)
            delta += float((old-tree.predict(rows)).mean())
        path.intercept_ += delta
