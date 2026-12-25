"""054. Nested moment estimates for paired loss differences on a fixed panel."""

import numpy as np


_TASKS, _REPEATS, _DRAWS = 12, 8, 5
DESIGNS = ((8, 1), (8, 5), (8, 10), (16, 5), (40, 1), (80, 1))


def _panels(rows, tasks, methods):
    """Align the same task, training split and algorithm draw before differencing."""
    index = {name: i for i, name in enumerate(tasks)}
    if len(index) != _TASKS or len(tasks) != _TASKS or "all" in index:
        raise ValueError("Expected 12 unique task names, excluding the 'all' summary")
    data = {method: np.full((_TASKS, _REPEATS, _DRAWS), np.nan) for method in methods}
    for row in rows:
        name, method = row["task"], row["method"]
        if method not in data:
            continue
        repeat, draw = row["repeat"], row["draw"]
        if (name not in index
                or not isinstance(repeat, (int, np.integer)) or not 0 <= repeat < _REPEATS
                or not isinstance(draw, (int, np.integer)) or not 0 <= draw < _DRAWS
                or isinstance(repeat, bool) or isinstance(draw, bool)):
            raise ValueError(f"Unexpected variance cell {(name, method, repeat, draw)}")
        key = (index[name], repeat, draw)
        if not np.isnan(data[method][key]):
            raise ValueError(f"Duplicate variance cell {(name, method, repeat, draw)}")
        loss = float(row["logloss"])
        if not np.isfinite(loss) or loss < 0:
            raise ValueError(f"Invalid logloss for {(name, method, repeat, draw)}")
        data[method][key] = loss
    for method, panel in data.items():
        if np.isnan(panel).any():
            raise ValueError(f"Incomplete 12 x 8 x 5 variance panel for {method}")
    return data


def _moments(delta):
    # Subtract an anchor before computing variances so deterministic copies yield
    # exactly zero even when summing five equal floats would round their mean.
    seed = np.var(delta - delta[:, :, :1], axis=2, ddof=1).mean(axis=1)
    split_means = delta.mean(axis=2)
    split_observed = np.var(split_means - split_means[:, :1], axis=1, ddof=1)
    return split_means.mean(axis=1), seed, split_observed


def variance_tables(rows, tasks, contrasts):
    """Return task/pooled components and precision projections in contrast order.

    The caller supplies one balanced budget and tuning policy. See
    research/variance-054.md for assumptions and interpretation of the two SEs.
    """
    tasks, contrasts = tuple(tasks), tuple(map(tuple, contrasts))
    if (not contrasts or len(set(contrasts)) != len(contrasts)
            or any(left == right for left, right in contrasts)):
        raise ValueError("Expected unique paired contrasts of distinct methods")
    panels = _panels(rows, tasks, dict.fromkeys(m for pair in contrasts for m in pair))
    components, designs = [], []
    for left, right in contrasts:
        means, seeds, observed = _moments(panels[left] - panels[right])
        for task, mean, seed, split_obs in zip(
                (*tasks, "all"), np.append(means, means.mean()), np.append(seeds, seeds.mean()),
                np.append(observed, observed.mean()), strict=True):
            split_raw = float(split_obs - seed / _DRAWS)
            components.append(dict(
                left=left, right=right, task=task, mean=float(mean), seed_var=float(seed),
                split_mean_var=float(split_obs), split_var_raw=split_raw,
                split_var=max(0., split_raw), mean_noise_raw=float(split_obs / _REPEATS)))

        # Pool signed moments before zero truncation. Correct the empirical
        # between-task variance using the observed precision of each task mean.
        pooled = components[-1]
        task_obs = float(np.var(means - means[0], ddof=1))
        task_raw = task_obs - pooled["mean_noise_raw"]
        task_var = max(0., task_raw)
        for repeats, draws in DESIGNS:
            seed_noise = pooled["seed_var"] / draws
            mc_raw = (pooled["split_var_raw"] + seed_noise) / (repeats * _TASKS)
            mc = (pooled["split_var"] + seed_noise) / (repeats * _TASKS)
            designs.append(dict(
                left=left, right=right, tasks=_TASKS, repeats=repeats, draws=draws,
                pairs_per_task=repeats * draws, mean=pooled["mean"], seed_var=pooled["seed_var"],
                split_var_raw=pooled["split_var_raw"], split_var=pooled["split_var"],
                task_mean_var=task_obs, task_var_raw=task_raw, task_var=task_var,
                mc_var_raw=mc_raw, population_var_raw=mc_raw + task_raw / _TASKS,
                mc_se=mc ** .5, population_se=(mc + task_var / _TASKS) ** .5))
    return components, designs
