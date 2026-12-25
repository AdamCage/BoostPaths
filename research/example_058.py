"""One fixed root with two near copies. Run with Python and NumPy only."""

import numpy as np


def profiles(n, r):
    """Columns are A1, A2, B. Only the first block of eight carries signal."""
    blocks = (n - r) // 8
    a = np.repeat([-1, 1], 4)
    b = np.tile([-1, -1, 1, 1], 2)
    x = np.tile(np.column_stack((a, a, b)), (blocks, 1))
    y = np.tile([0, 1], 4 * blocks)
    y[:8] = [0, 0, 0, 1, 0, 1, 1, 1]
    h = np.ones((1, 1))
    while len(h) < r:
        h = np.block([[h, h], [h, -h]])
    return np.vstack((x, h[:, [3, 4, 1]])), np.r_[y, (1 + h[:, 2]) / 2]


def main():
    n, r, m, c = 512, 32, 2, 2
    tau, eta, beta = 0.25, 0.07, 3.0
    x, y = profiles(n, r)
    np.testing.assert_array_equal(x.sum(axis=0), 0)
    np.testing.assert_equal(y.mean(), 0.5)
    np.testing.assert_array_equal(x.T @ (y - 0.5), c)
    np.testing.assert_array_equal(x.T @ x, [[n, n - r, 0], [n - r, n, 0], [0, 0, n]])

    # All gains coincide. Noise affects the chosen split only.
    d = n / 8 + beta
    gain = c**2 / (2 * d)
    logits = eta * c * x / (2 * d)
    seed, draws, batch = 20261225, 100000, 1000
    rng = np.random.Generator(np.random.PCG64(seed))
    counts = np.zeros(m + 1, dtype=int)
    for start in range(0, draws, batch):
        xi = rng.standard_normal((min(batch, draws - start), n))
        z = -(xi @ x) / np.sqrt(n)  # One noise vector per draw across all columns.
        score = gain + tau * c * np.sqrt(n) * z / (2 * d)
        counts += np.bincount(score.argmax(axis=1), minlength=m + 1)

    t = np.mean(x[:, 0] != x[:, 1])
    p = 0.5 + np.arccos(1 - t) / (2 * np.pi)  # Closed form for m = 2.
    freq = counts / draws
    observed = freq[:m].sum()
    se = np.sqrt(p * (1 - p) / draws)
    print(f"seed={seed}  draws={draws}  wins [A1 A2 B]={counts}")
    print(
        f"P(A family)  shared MC={observed:.7f}  exact={p:.7f}  "
        f"SE={se:.7f}  z={(observed - p) / se:+.3f}  independent={m / (m + 1):.7f}"
    )

    # Average conditional log losses over the original rows, then over splits.
    shared = np.array([p / 2, p / 2, 1 - p])
    print("world    shared MC       MC SE    shared exact    independent    exact gap")
    for world, signal in [("B", x[:, 2]), ("A1", x[:, 0]), ("null", np.zeros(n))]:
        prob = 0.5 + 0.25 * signal[:, None]
        losses = (np.logaddexp(0, logits) - prob * logits).mean(axis=0)
        risk = shared @ losses
        independent = losses.mean()  # Exchangeable independent scores.
        mc_se = np.sqrt(shared @ (losses - risk) ** 2 / draws)
        print(
            f"{world:5} {freq @ losses:13.9f}  {mc_se:10.3g}  {risk:14.9f}  "
            f"{independent:13.9f}  {risk - independent:+.9f}"
        )


if __name__ == "__main__":
    main()
