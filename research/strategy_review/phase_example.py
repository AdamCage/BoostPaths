"""Reproduce the CART root switch example, one recorded training history."""
from phase_cart import HERE, DecisionTreeRegressor, fit_path, laws, np, pd, softmax


def main():
    x, y, seed = laws.draw("separation", 2, "additive", 128, 3)
    x = x.astype(np.float32)
    models = {}
    p = fit_path(x, y, x[:0], 2, "late", seed, observer=lambda t, m: models.update({t: m}))
    w = .16 * (np.eye(2)[y] - softmax(p[33], axis=1))
    v = models[33].predict(x)
    for prop in ("feature", "threshold"):
        np.testing.assert_array_equal(getattr(models[33].tree_, prop), getattr(models[34].tree_, prop))
    rows = []
    for strength in (0, 2, 8):
        trial = DecisionTreeRegressor(max_depth=1, min_samples_leaf=6, random_state=seed+34)
        node = trial.fit(x, .2*(w + strength*v)).tree_
        j, cut = node.feature[0], node.threshold[0]
        left = x[:, j] <= cut
        scale = left.sum() * (~left).sum() / len(x)
        row = dict(selected_at=strength, feature=j, threshold=cut, n_left=left.sum())
        for u in (0, 2, 8):
            z = w + u*v
            row[f"gain_{u}"] = scale * np.square(z[left].mean(0)-z[~left].mean(0)).sum()
        rows.append(row)
    df = pd.DataFrame(rows)
    assert len(df.drop_duplicates(["feature", "threshold"])) == 3
    print(df.to_string(index=False))
    df.to_csv(HERE / "phase_example.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
