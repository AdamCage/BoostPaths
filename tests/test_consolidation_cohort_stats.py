"""Source weighting and identity exclusions in the cohort contrasts."""
import pytest

from research.consolidation import cohort_controls_stats as st


def test_repeated_families_only():
    folds, ledger, records = [], [], []
    for family, uniform in (("patients", False), ("animals", True), ("chemical", False)):
        for fold in (0, 1):
            key = dict(task=family, family=family, fold=fold)
            info = dict(key, full_cpu=30., repeated=True, uniform=uniform,
                        replica=True, sha256="job", models={})
            for arm in st.c.ARMS:
                raw = dict(key, entry="job", status="ok", sha256="same", cpu=1.,
                           wall=2., p95=.1, rss=100., method=arm)
                ledger.append(raw)
                # The balancing effect reverses when scoring subjects.
                effect = .1 if arm=="balanced" and not uniform else 0.
                folds.append(dict(raw, loss=1.+effect, unit_loss=1.-effect))
                info["models"][arm] = dict(trees=1, splits=20, reduced=10, factor_sum=13.,
                                           curvature=4., adjusted=3.)
            records.append(info)
    records.append(dict(task="singleton", family="singleton", fold=0, full_cpu=.2,
                        repeated=False, identity=dict(temporal=False, identical=True, train=110, stop=20)))
    output = st.summaries(folds, records, ledger)
    assert len(output["identity"]) == 1
    assert len(output["control_sources"]) == len(st.c.ARMS)*3
    assert output["curvature"][0]["retained"] == pytest.approx(.75)
    for r in output["controls"]:
        if r["contrast"] == "balanced-weave":
            assert r["families"] == 2 and r["excluded"] == 1
            assert r["mean"] == pytest.approx(.1 if r["metric"] == "loss" else -.1)
        if r["contrast"] == "cohort-balanced":
            assert r["families"] == 3 and r["excluded"] == 0
    folds[0]["sha256"] = "changed"
    with pytest.raises(ValueError, match="receipt"):
        st.summaries(folds, records, ledger)


def test_treating_identity_as_evidence_is_an_error():
    tasks = {"equal": {k: dict(uniform=True, loss=.5, unit_loss=.5) for k in st.c.ARMS}}
    tasks["equal"]["weave"]["loss"] = .9
    with pytest.raises(ValueError, match="identity"):
        st.contrasts(tasks)
