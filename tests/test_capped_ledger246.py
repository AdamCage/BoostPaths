"""Synthetic, dependency-free clock records. No fitted models or source data."""
from copy import deepcopy
from hashlib import sha256
import json
from math import nextafter
import struct
from types import SimpleNamespace

import pytest

from research.capped246 import ledger


MODES = ("flat", "jump", "catboost", "lightgbm", "xgboost")
POLICIES = {m: (m, None) for m in MODES}
POLICIES.update({m+"_global": (m, "global") for m in MODES})
POLICIES["relay"] = ("flat", "relay")


def _record(t, m, i, best, raw, simple, relay):
    pair = [{"raw": raw[j], "global": simple[j]} for j in (0, 1)]
    if m == "flat":
        for j in (0, 1):
            pair[j]["relay"] = relay[j]
    return dict(key=[t, m, i], best=best, clock=pair)


def _example():
    # Raw clocks exchange places, then three proposals consume no raw ticks.
    # The second trial ties and the last wins by one floating-point step.
    losses = [.5, .5, .75, .49, .5, nextafter(.49, 0.)]
    raw = [(9, 1), (1, 9), (0, 0), (0, 0), (0, 0), (5, 7)]
    simple = {0: (2, 3), 3: (4, 1), 5: (1, 4)}
    relay = {0: (1, 7), 3: (5, 2), 5: (6, 1)}
    return [_record("synthetic", "flat", i, loss, raw[i], simple.get(i, (900, 900)),
                    relay.get(i, (900, 900))) for i, loss in enumerate(losses)]


@pytest.mark.parametrize("policy,one,two", [
    ("flat", [9, 10, 10, 10, 10, 15], [1, 10, 10, 10, 10, 17]),
    ("flat_global", [11, 12, 12, 16, 16, 22], [4, 13, 13, 14, 14, 25]),
    ("relay", [10, 11, 11, 16, 16, 27], [8, 17, 17, 19, 19, 27]),
])
def test_hand_counted_clocks_and_strict_incumbents(policy, one, two):
    rows = _example()
    before = deepcopy(rows)
    line = ledger.schedule(rows, policy)
    assert rows == before
    assert line == [dict(used=i+1, winner=w, one=one[i], two=two[i], both=max(one[i], two[i]))
                    for i, w in enumerate([0, 0, 0, 3, 3, 5])]
    # Non-winners must not be charged, even when their calibration is expensive.
    for i in [1, 2, 4]:
        for clock in rows[i]["clock"]:
            clock.update({"global": 0, "relay": 0})
    assert ledger.schedule(rows, policy) == line


def test_equal_timestamps_allow_rightmost_complete_slot_and_no_lookahead():
    line = ledger.schedule(_example(), "flat")
    assert ledger.pick(line, 9)["used"] == 1
    assert ledger.pick(line, 10) == line[4]
    assert ledger.pick(line, 16)["winner"] == 3
    assert ledger.pick(line, 16, "one")["winner"] == 5
    assert ledger.pick(line, 16, "two")["winner"] == 3
    assert ledger.pick(line, 17)["winner"] == 5
    assert ledger.pick(line, 10**12) == line[-1]
    with pytest.raises(ValueError, match="No completed"):
        ledger.pick(line, 8)
    for bad in (list(reversed(_example())), _example()[1:]):
        with pytest.raises(ValueError, match="order"):
            ledger.schedule(bad, "flat")
    for policy in ("catboost_global", "unexpected"):
        with pytest.raises(ValueError):
            ledger.schedule(_example(), policy)


def _rows():
    rows = {}
    for t, task in enumerate(ledger.TASKS):
        for j, mode in enumerate(MODES):
            for i in range(12):
                loss = ((3*t + 2*j + i*i + 5*i) % 17 + 1)/20
                raw = ((i+2*j+t) % 7, (i+3*j+2*t) % 9)
                simple = (2*i % 5, (i+j) % 5)
                relay = ((i+t) % 6, 2*i % 9)
                # The cap must include calibrated methods, and is local to each task.
                if (t, mode, i) == (0, "flat", 0):
                    relay = (200, 1)
                if (t, mode, i) == (1, "catboost", 0):
                    simple = (1, 120)
                rows[task, mode, i] = _record(task, mode, i, loss, raw, simple, relay)
    return rows


def _prefix(group, fee):
    """Recompute every prefix from scratch using raw-loss order statistics."""
    out = []
    for k in range(1, 13):
        rows = group[:k]
        best = min((r["best"], i) for i, r in enumerate(rows))[1]
        updates = [r for i, r in enumerate(rows) if all(r["best"] < a["best"] for a in rows[:i])]
        cost = [sum(r["clock"][j]["raw"] for r in rows) for j in (0, 1)]
        if fee is not None:
            for j in (0, 1):
                cost[j] += sum(r["clock"][j][fee] for r in updates)
        out.append(dict(used=k, winner=best, one=cost[0], two=cost[1], both=max(cost)))
    return out


def test_all_policies_shared_cap_full_clock_cross_check_and_job_coverage():
    rows = _rows()
    assert ledger.keys() == list(rows) and len(rows) == 660
    assert tuple(POLICIES) == ledger.POLICIES
    decisions = ledger.decisions(rows)
    assert tuple(decisions) == ledger.TASKS
    expected_jobs = set()
    for t, answer in decisions.items():
        expected = {}
        for policy, (m, fee) in POLICIES.items():
            path = [rows[t, m, i] for i in range(12)]
            expected[policy] = _prefix(path, fee)
            expected_jobs.update((t, m, row["winner"]) for row in expected[policy])
        first = max(line[0][c] for line in expected.values() for c in ("one", "two"))
        common = max(line[2][c] for line in expected.values() for c in ("one", "two"))
        assert (answer["start"], answer["cap"]) == (first, common)
        if t in ledger.TASKS[:2]:
            expensive = "relay" if t == ledger.TASKS[0] else "catboost_global"
            assert expected[expensive][2]["both"] == common
            assert common > max(expected[m][2]["both"] for m in MODES)
        assert set(answer["policies"]) == set(expected)
        for p, line in expected.items():
            result = answer["policies"][p]
            assert result["line"] == line
            a, b = [sum(entry[c] <= common for entry in line) for c in ("one", "two")]
            assert result["choices"] == dict(three=3, twelve=12, one=a, two=b, matched=min(a, b))
            assert min(a, b) >= 3
            for budget in range(first, common+1):
                # Only entire slots completed on both passes are accessible.
                affordable = [e for e in line if e["one"] <= budget and e["two"] <= budget]
                assert ledger.pick(result["line"], budget) == affordable[-1]
    assert ledger.jobs(decisions) == sorted(expected_jobs)
    assert len(ledger.TASKS)*len(MODES) < len(expected_jobs) < len(rows)
    assert ledger.decisions(dict(reversed(list(rows.items())))) == decisions


def test_three_slots_are_distinct_from_both_clock_and_unlimited_cuts():
    rows = _rows()
    t = ledger.TASKS[0]
    for i in range(12):
        ticks = (4, 2) if i < 3 else (0, 2) if i < 5 else (2, 2)
        rows[t, "flat", i] = _record(t, "flat", i, 1./(i+1), ticks, (0, 0), (0, 0))
        for m in MODES[1:]:
            rows[t, m, i] = _record(t, m, i, .5, (1, 1), (0, 0), (0, 0))
    result = ledger.panel(rows, t)
    assert result["cap"] == 12
    flat = result["policies"]["flat"]
    assert flat["choices"] == dict(three=3, matched=5, one=5, two=6, twelve=12)
    assert [flat["line"][flat["choices"][k]-1]["winner"]
            for k in ("three", "matched", "twelve")] == [2, 4, 11]
    assert result["policies"]["jump"]["choices"]["matched"] == 12
    assert (t, "flat", 3) in ledger.jobs({t: result})  # Also needed at fixed count four.
    for m in MODES:
        for clock in rows[t, m, 0]["clock"]:
            clock.update(dict.fromkeys(clock, 0))
    with pytest.raises(ValueError, match="resolution"):
        ledger.panel(rows, t)


def _archive():
    """An entirely in-memory protocol and journal with independently hashed curves."""
    plan = dict(tasks=ledger.TASKS, modes=MODES, seed=246011, slots=12, cap=1536, files={},
                meta={t: {"n": [256, 64, 128]} for t in ledger.TASKS},
                grid={t: {m: [{"trial": i} for i in range(12)] for m in MODES} for t in ledger.TASKS})
    records = _rows()
    for (t, m, i), row in records.items():
        a = row["best"]
        curve = [1., a] + [a]*50
        kinds = ["global", "relay"] if m == "flat" else ["global"]
        cal = {k: dict(theta=[0.]*(2 if k == "global" else 4), gap=0.,
                       prior=64*a, cost=64*a, error=0.) for k in kinds}
        digest = sha256(b"".join(struct.pack("<d", v) for v in curve)).hexdigest()
        row.update(params=plan["grid"][t][m][i].copy(), curve=curve, rounds=2,
                   kept=1 if m == "lightgbm" else 2, hash=digest, checked=a, cal=cal)
    return plan, list(records.values())


def test_in_memory_archive_coverage_and_precision_checks(monkeypatch):
    plan, rows = _archive()
    monkeypatch.setattr(ledger, "PLAN", SimpleNamespace(read_bytes=lambda: json.dumps(plan).encode()))

    def check(records):
        raw = b"".join(ledger.encode(r) for r in records)
        monkeypatch.setattr(ledger, "TRIALS", SimpleNamespace(read_bytes=lambda: raw))
        return ledger.verify_search()

    assert list(check(rows)) == ledger.keys()
    for bad in (rows[:-1], [rows[1], rows[0], *rows[2:]], rows+[rows[0]]):
        with pytest.raises(ValueError):
            check(bad)
    record = rows[0]
    ledger.validate(dict(record, clock=record["clock"][:1]), plan, pair=False)
    for change in (dict(clock=record["clock"][:1]), dict(params={}), dict(hash=""),
                   dict(kept=1), dict(rounds=3), dict(cal={}), dict(checked=.01+record["best"])):
        with pytest.raises(ValueError):
            ledger.validate(dict(record, **change), plan)
    for ticks in (-1, True, 2.5):
        bad = deepcopy(record)
        bad["clock"][1]["relay"] = ticks
        with pytest.raises(ValueError, match="CPU measurement"):
            ledger.validate(bad, plan)
    for curve in (record["curve"][:-1], record["curve"]+[record["best"]]):
        with pytest.raises(ValueError, match="Stopping|patience"):
            ledger.validate(dict(record, curve=curve, hash=ledger.path_hash(curve)), plan)
