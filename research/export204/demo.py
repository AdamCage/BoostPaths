"""Offline example. Run python -m research.export204.demo from the project root."""
from math import comb

import numpy as np

from boostpaths.aligned_routes import AlignedRouteBoost
from boostpaths.fast_routes import CompiledAligned
from boostpaths.route_rules import regions
from boostpaths.subtree_trace import trace


def sample():
    """Three continuous sensors and a mode represented by three indicators."""
    rng = np.random.default_rng(204)
    sensors = rng.normal(size=(1056, 3))
    mode = rng.integers(3, size=len(sensors))
    x = np.column_stack((sensors, np.eye(3)[mode]))
    groups = np.array([0, 1, 2, 3, 3, 3])
    odd = (sensors > [-0.50, -0.37, -0.43]).sum(axis=1) % 2
    p = 0.13 + 0.74 * odd + 0.09 * (mode - 1)
    y = (rng.random(len(p)) < p).astype(int)
    return x[:1024], y[:1024], x[1024:], groups


def direct_shapley(model, row, reference, groups):
    """Independent check for a small example only. Four fields give 16 rows."""
    d = int(groups.max()) + 1
    masks = range(1 << d)
    hybrids = np.array([np.where(mask & (1 << groups), row, reference) for mask in masks])
    f = model.decision_function(hybrids)
    return np.array([
        sum((f[m | (1 << j)] - f[m]) / (d * comb(d - 1, m.bit_count()))
            for m in masks if not m & (1 << j))
        for j in range(d)
    ])


def same_bits(actual, expected):
    """Compare float64 arrays, including signed zeros."""
    a, b = np.asarray(actual), np.asarray(expected)
    if a.dtype != np.float64 or b.dtype != np.float64:
        raise TypeError("Expected float64 output")
    np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64), strict=True)


def main():
    x, y, test, groups = sample()
    model = AlignedRouteBoost(n_estimators=16, random_state=204, alignment="refine")
    model.fit(x, y, groups=groups, validation_indices=np.arange(824, 1024))
    snapshot = CompiledAligned().capture(model)

    logits = snapshot.decision_function(test)
    proba = snapshot.predict_proba(test)
    labels = snapshot.predict(test)
    same_bits(logits, model.decision_function(test))
    same_bits(proba, model.predict_proba(test))
    np.testing.assert_array_equal(labels, model.predict(test))
    print(f"Rounds per path {model.rounds_.tolist()}")
    print(f"Extra codebooks {len(snapshot.origins_) - x.shape[1]}")
    print(f"First row   P(class {snapshot.classes_[1]}) = {proba[0, 1]:.6f}   label = {labels[0]}")

    # Pass groups again so all three mode indicators move together.
    reference = x[2]  # A training row with a different mode from the first test row.
    base, phi = snapshot.explain(test, reference=reference, groups=groups)
    original_base, original_phi = model.explain(test, reference=reference, groups=groups)
    same_bits(base, original_base)
    same_bits(phi, original_phi)
    np.testing.assert_allclose(base + phi.sum(axis=1), logits, rtol=0, atol=1e-12)
    expected = direct_shapley(model, test[0], reference, groups)
    np.testing.assert_allclose(phi[0], expected, rtol=0, atol=1e-12)
    print(f"Logit {logits[0]:+.6f}   reference {base:+.6f}")
    for name, value in zip(("sensor_A", "sensor_B", "sensor_C", "mode"), phi[0], strict=True):
        print(f"  {name:10} {value:+.6f}")

    # A separate decomposition by tree, using the original fitted model.
    bias, parts = trace(model, test[0])
    total = bias + sum(t.contribution for t in parts)
    np.testing.assert_allclose(total, logits[0], rtol=0, atol=1e-12)
    tree, step = max(((t, s) for t in parts for s in t.decisions),
                     key=lambda pair: len(pair[1].columns))
    boxes = regions(model, tree.path, tree.tree, step.depth, step.parent)
    box, = (r for r in boxes if r.contains(test[0]))
    np.testing.assert_equal(box.branch, step.branch)
    print(f"Path {tree.path}, tree {tree.tree}, depth {step.depth}, parent {step.parent}")
    names = ("sensor_A", "sensor_B", "sensor_C", "mode_0", "mode_1", "mode_2")
    print(f"  {step.family}   {box.describe(names)} -> branch {box.branch}")
    print(f"Verified {len(test)} predictions and grouped explanations, first-row game and trace.")


if __name__ == "__main__":
    main()
