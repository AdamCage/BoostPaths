import pytest

from boostpaths.validation_choice import choose, compare


def pool():
    return [dict(world="w", rep=0, size=1, profile="p", engine="a", start=i, fingerprint=str(i),
                 validation=val, C=4-i, Cpi=i, residual=4-2*i, train=i, test=i, risk=i, leaves=n)
            for i, (val, n) in enumerate(((.2001, 200), (.2, 100), (.2003, 99), (.2004, 100)))]


def test_skip_incompatible_size_and_resist_test_changes():
    rows = pool()
    plan = choose(rows)
    assert plan == dict(leader=1, alternate=2, C=2, Cpi=1, residual=2)
    result, = compare(rows)
    assert result["changed"] == result["paired"] == 1
    assert result["C_test"] == 1 and result["C_random_test"] == pytest.approx(.5)
    for r in rows:
        del r["test"], r["risk"]
    assert choose(rows) == plan


def test_fallback_is_part_of_policy():
    rows = pool()[:2]
    result, = compare(rows)
    assert result["changed"] == result["paired"] == 0
    assert result["C_test"] == result["C_random_test"] == 0
    rows[0].update(leaves=100, validation=.202)
    assert choose(rows)["alternate"] == 1
    rows[0].update(validation=.2)
    assert choose(rows)["leader"] == 0
    rows[1]["C"] = rows[0]["C"]
    assert choose(rows)["C"] == 0
