"""Preflight on synthetic seed 190, train/validation only."""

from .experiment import (
    OUT,
    CLOCK,
    data,
    dictionary,
    train,
    methods,
    warm,
    write,
    pack,
    ExpressionBoost,
)


def main():
    warm()
    d = data.load("ros", 190)
    rows = []
    for depth, rate, cap in [(8, 0.05, 24), (6, 0.1, 24)]:
        t = CLOCK()
        m = ExpressionBoost(
            n_estimators=cap,
            max_depth=depth,
            learning_rate=rate,
            seed=190,
            log_candidates=True,
        )
        m.fit(d.train.X, d.train.y, eval_set=(d.valid.X, d.valid.y))
        rows.append(
            dict(
                depth=depth, rate=rate, steps=cap, cpu=CLOCK() - t, nodes=len(m.trees_)
            )
        )
    t = CLOCK()
    bank, _, sizes = dictionary.select(d.train.X, d.train.y, d.eligible, 190)
    selection = CLOCK() - t
    fixed = {}
    for method in methods(d, False, False):
        t = CLOCK()
        model, log = train(d, method, 0, 190, bank)
        fixed[method] = dict(log, cpu=CLOCK() - t)
        print(method, fixed[method]["cpu"], flush=True)
    write(
        OUT / "pilot.json",
        pack(
            dict(
                seed=190,
                table="ros",
                cap24=rows,
                selection=selection,
                sizes=sizes,
                fixed=fixed,
            )
        ),
    )


if __name__ == "__main__":
    main()
