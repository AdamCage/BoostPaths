"""Verify oracle aggregates, draw their simultaneity map and summarize time windows."""
import json

import oracle as m
import numpy as np
import pandas as pd


KEY = ["k", "world", "n", "scale", "grid"]


def verify_decisions():
    # First-minimum rule, tie, three distinct levels of available information.
    risks = np.array([[0, 0, 3, 5], [2, 1, 0, 2], [4, 1, 1, 0]], dtype=float)
    groups = np.array([3, 3, 9, 9])
    repeated = np.stack((risks, risks[::-1]))
    rules = m.decisions(risks, groups)
    np.testing.assert_array_equal(rules["global_"], [1, 1, 1, 1])
    np.testing.assert_array_equal(rules["group"], [0, 0, 2, 2])
    np.testing.assert_array_equal(rules["point"], [0, 0, 1, 2])
    for level, chosen in m.decisions(repeated, groups).items():
        np.testing.assert_array_equal(chosen[0], rules[level])
        for i in range(len(repeated)):
            by_hand = np.mean([repeated[i, row, j] for j, row in enumerate(chosen[i])])
            assert m.evaluate(repeated, chosen)[i] == by_hand
    states = np.array([[0, -1, 1, -1, 1, 1], [0, 0, 0, 0, 0, -1], [0, -1, 1, 1, -1, 1]])
    tracker = np.zeros((3, 6), dtype=np.int8)
    for row in states:
        m.update(tracker, row)
    np.testing.assert_array_equal(tracker[2], [0, 0, 0, 1, 1, 2])
    assert m.summarize_turns(tracker, "toy")["toy_single"] == 1/6
    np.testing.assert_array_equal(m.direction(np.array([-2., -1., 0., 1., 2.]), 1.), [-1, 0, 0, 0, 1])


def check_outputs():
    stamp = json.loads((m.HERE/"oracle-checks.json").read_text(encoding="utf-8"))
    for name, want in stamp["sha256_LF"].items():
        f = {"phase_model.py": m.ROOT/"src/boostpaths/phase_model.py",
             "laws.py": m.HERE.parent/"two_phase/laws.py"}.get(name, m.HERE/name)
        assert m.digest(f) == want, f
    p, t, d, s = (pd.read_csv(m.path(name)) for name in ("policies", "times", "intervals", "turns"))
    assert [len(x) for x in (p, t, d, s)] == [80, 3360, 9840, 240]
    for data, extra in ((p, []), (t, ["step"]), (d, ["tau", "left"]), (s, ["tau"])):
        assert not data.duplicated(KEY+extra).any()
    for name in ("point", "group", "global_choice", "retro_point", "retro_global"):
        np.testing.assert_allclose(t.groupby(KEY)[name].sum(), 1.)
    for name in ("point", "group", "global"):
        np.testing.assert_allclose(p[name+"_gain"], p.global_heldout-p[name+"_heldout"], atol=1e-10)
        np.testing.assert_allclose(p[name+"_retro_gain"], p.global_retro-p[name+"_retro"], atol=1e-10)
        assert (p[name+"_choice_cost"] > -1e-11).all()
    for name in ("fit", "avg"):
        cols = ["quiet", "falling", "rising", "single", "reverse", "many"]
        np.testing.assert_allclose(s[[name+"_"+c for c in cols]].sum(axis=1), 1.)
    for prefix in ("down", "up"):
        assert (d[prefix+"_repeated"] <= d[prefix]+1e-10).all()
    coarse, dense = (t[t.grid == g].set_index(KEY[:-1]+["step"]) for g in ("coarse", "dense"))
    for name in ("mean_risk_ab", "mean_risk_c"):
        np.testing.assert_allclose(coarse[name], dense.loc[coarse.index, name], atol=1e-11)
    for name in ("global", "group", "point"):
        for what in ("self_risk", "retro"):
            per_grid = p.pivot(index=KEY[:-1], columns="grid", values=name+"_"+what)
            assert (per_grid.dense <= per_grid.coarse+1e-11).all()
    d = d[(d.tau == .001) & (d.grid == "coarse") & (d.scale == "main")].copy()
    s = s[(s.tau == .001) & (s.grid == "coarse") & (s.scale == "main")].copy()
    assert len(d) == 544 and d.confirmed.notna().all()
    np.testing.assert_array_equal(d.groupby(KEY).confirmed.sum(), s.set_index(KEY).sort_index().confirmed)
    np.testing.assert_array_equal(d.confirmed, d.joint_p < .05/544)
    assert (d.confirmed <= d.mixed).all()
    d["smaller"] = d[["down", "up"]].min(axis=1)
    d["repeated"] = d[["down_repeated", "up_repeated"]].min(axis=1)
    return d


def contrasts(p, t, d):
    """Supplementary descriptive checks. No extra inference after selection."""
    out = []
    for row in p.itertuples(index=False):
        x = t[(t.k == row.k) & (t.world == row.world) & (t.n == row.n)
              & (t.scale == row.scale) & (t.grid == row.grid)]
        y = d[(d.k == row.k) & (d.world == row.world) & (d.n == row.n)]
        data = {key: getattr(row, key) for key in KEY}
        data["global_vs_last"] = row.held_65-row.global_heldout
        data["global_vs_start"] = row.held_0-row.global_heldout
        data["point_vs_group"] = row.group_heldout-row.point_heldout
        for rule in ("group", "point"):
            permuted = x[rule].dot(x.mean_risk_c)
            data[rule+"_vs_permuted"] = permuted-getattr(row, rule+"_heldout")
            data[rule+"_perm_vs_global"] = row.global_heldout-permuted
            data[rule+"_gain_overstatement"] = getattr(row, rule+"_apparent_gain")-getattr(row, rule+"_gain")
            assert abs(data[rule+"_vs_permuted"] + data[rule+"_perm_vs_global"]
                       - getattr(row, rule+"_gain")) < 1e-10
        if row.scale == "main" and row.grid == "coarse":
            data["replicated10"] = (y.repeated >= .1).sum()
            data["replicated10_and_confirmed"] = ((y.repeated >= .1) & (y.confirmed == 1)).sum()
            for name in ("mixed", "confirmed"):
                data[name+"_end_steps"] = " ".join(map(str, y.loc[y[name] == 1, "right"]))
        out.append(data)
    pd.DataFrame(out).to_csv(m.path("supplement"), index=False, lineterminator="\n", float_format="%.12g")


def plot(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    terms = ["Сумма", "Пары", "Гладкий", "Редкая группа"]
    tasks = ["Регрессия", "2 класса", "3 класса", "8 классов"]
    labels = [task+" · "+term for task in tasks for term in terms]
    fig, axes = plt.subplots(1, 2, figsize=(15.3, 7.7), sharey=True)
    fig.subplots_adjust(left=.16, right=.985, bottom=.14, top=.86, wspace=.06)
    for ax, n in zip(axes, m.SIZES, strict=True):
        x = d[d.n == n]
        assert list(x.drop_duplicates(["k", "world"])[["k", "world"]].itertuples(index=False, name=None)) == [
            (k, world) for k in m.K for world in m.WORLDS]
        a = x.smaller.to_numpy().reshape(16, 17)
        flags = x.confirmed.to_numpy().reshape(16, 17)
        ax.imshow(a, vmin=0, vmax=.45, cmap="Blues", aspect="auto")
        for row, col in np.ndindex(a.shape):
            if a[row, col] >= .1:
                ax.text(col, row, f"{100*a[row, col]:.0f}", ha="center", va="center",
                        color="white" if a[row, col] > .27 else "#1c3453", fontsize=9)
            if flags[row, col]:
                ax.add_patch(Rectangle((col-.465, row-.46), .93, .92,
                                       fill=False, lw=2., edgecolor="#e7681e"))
        ax.set_xticks(np.arange(17), m.GRIDS["coarse"][1:])
        ax.set_yticks(np.arange(16), labels)
        ax.tick_params(length=0, pad=6, labelsize=10)
        for r in (3.5, 7.5, 11.5):
            ax.axhline(r, color="#778399", lw=.9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"Train из {n} строк", fontsize=14, fontweight="bold", pad=10)
        ax.set_xlabel("Правый конец интервала обучения, деревьев", fontsize=11, labelpad=9)
    fig.text(.02, .947, "Когда очередной блок деревьев помогает одним объектам и вредит другим?", fontsize=18,
             color="#152d45", weight="bold")
    fig.text(.02, .024, "Синий фон — доля меньшей группы на A+B, число в % при охвате от 10% в обе стороны. "
             "Оранжевая рамка — оба направления в среднем подтверждены на C.", fontsize=11, color="#293b51")
    fig.savefig(m.HERE/"oracle-windows.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    verify_decisions()
    summary = check_outputs()
    contrasts(pd.read_csv(m.path("policies")), pd.read_csv(m.path("times")), summary)
    plot(summary)
    print("Validated aggregate tables, source hashes and toy cases.")
