"""Fixed-root multiplicity diagnostic for 056. No model fitting or panel data.

Only the CLI's explicit run action writes the two result files. Draws for all
arms and copy counts at one root share row and candidate indices. Outcomes
are grouped by partition of training rows, up to left/right exchange.
"""
import argparse
import csv
from dataclasses import dataclass
import gzip
from hashlib import sha256
import io
from pathlib import Path

import numpy as np
from numba import njit

from .noise_kernel import MODES, PLAIN, select


N, K, REPS, DRAWS = 128, 16, 64, 128
COPIES = (1, 4, 16)  # includes the original column
METHODS = ("plain", "shared", "independent", "uniform", "quadratic")
SCENARIOS = ("null", "tie")
EPS, TAU, L2, NMIN, HMIN = .10, .25, 3., 10, 1.
SEED = 560731
STATE_FILE = "multiplicity_states.csv.gz"
SUMMARY_FILE = "multiplicity_summary.csv"
KEYS = ("scenario", "redraw", "copies", "method")


def _rng(scenario, rep, stream):
    seed = np.random.SeedSequence([SEED, SCENARIOS.index(scenario), rep, stream])
    return np.random.Generator(np.random.PCG64(seed))


def _root(scenario, rep):
    """Balanced binary labels. In tie, the two centered splits are orthogonal."""
    rng = _rng(scenario, rep, 0)
    y = np.repeat(np.array([0, 1], np.int8), N//2)
    if scenario == "null":
        y = rng.permutation(y)
        bins = rng.integers(0, K, (N, 10), dtype=np.uint8)
        target = int(rng.integers(10))
    else:
        cells = np.array([[0, 0], [0, K-1], [K-1, 0], [K-1, K-1]], dtype=np.uint8)
        bins = np.vstack([np.repeat(cells, freq, axis=0)
                          for freq in ([16, 20, 20, 8], [16, 12, 12, 24])])
        order = rng.permutation(N)
        bins, y = bins[order], y[order]
        target = rep % 2
    return bins, y, target


def _designs(scenario, rep, base, target):
    """Nested suffixes. Redraw probability is distinct from probability of change."""
    rng = _rng(scenario, rep, 1)
    original = np.repeat(base[:, target, None], max(COPIES)-1, axis=1)
    mask = rng.random(original.shape) < .05
    fresh = rng.integers(0, K, size=original.shape, dtype=np.uint8)
    for redraw in ((0., .05) if scenario == "null" else (0.,)):
        extra = np.where(mask, fresh, original) if redraw else original
        for copies in COPIES:
            changed = np.count_nonzero(extra[:, :copies-1] != original[:, :copies-1])
            bins = np.asfortranarray(np.column_stack([base, extra[:, :copies-1]]))
            family = np.arange(bins.shape[1]) >= base.shape[1]
            family[target] = True
            yield redraw, copies, bins, family, int(changed)


@dataclass(frozen=True)
class _Partitions:
    # IDs are j*K+b, so the first encountered cut is the canonical representative.
    representative: np.ndarray
    member: np.ndarray
    family_group: np.ndarray
    admitted: np.ndarray
    feasible: int
    unique: int
    qmax: float


def _partitions(bins, y, family):
    """Independent structural eligibility, exact partitions and ordinary gate.

    All root Hessians equal 1/4 and the parent gradient sums to zero.
    Complementing a split therefore preserves Q exactly in this fixture.
    """
    g = .5-y.astype(float)
    if g.sum() != 0.:
        raise ValueError("This diagnostic requires a balanced root")
    size = bins.shape[1]*K
    rep = np.full(size, -1, np.int64)
    member = np.repeat(family, K)
    grouped = np.zeros(size, dtype=bool)
    gain = np.zeros(size)
    seen = {}
    for j in range(bins.shape[1]):
        for b in np.unique(bins[:, j])[:-1]:
            left = bins[:, j] <= b
            nl = int(left.sum())
            nr = len(y)-nl
            if min(nl, nr) < NMIN or min(nl, nr)*.25 < HMIN:
                continue
            code = j*K+int(b)
            key = np.packbits(left ^ left[0]).tobytes()
            rep[code] = seen.setdefault(key, code)
            if family[j]:
                grouped[rep[code]] = True
            gain[code] = g[left].sum()**2/(nl*.25+L2) + g[~left].sum()**2/(nr*.25+L2)
    qmax = float(gain.max())
    admitted = (gain > 0.) & (gain >= (1.-EPS)*qmax)
    return _Partitions(rep, member, grouped, admitted, int((rep >= 0).sum()), len(seen), qmax)


def _collapse(bins, draws, partitions):
    """Coalesce adjacent bins only at redundant cuts. Keep the first cut's draw.

    For retained original thresholds t_j, searchsorted(t, x, side='left')
    is <= j iff x <= t_j. This removes even partial column overlaps without
    changing the partition or the original priority of any retained cut.
    """
    rep = partitions.representative
    drop = ((rep >= 0) & (rep != np.arange(len(rep)))).reshape(-1, K)
    original = np.arange(len(rep), dtype=np.int64).reshape(-1, K)
    if not drop.any():
        return bins, draws, original.ravel()
    reduced = bins.copy(order="F")
    priorities = draws.copy(order="C")
    for j in np.flatnonzero(drop.any(axis=1)):
        # Only occupied levels define cuts. Keeping an empty bin after a
        # removed level would simply recreate that partition under a new ID.
        cuts = np.unique(bins[:, j])[:-1].astype(np.int64)
        keep = cuts[~drop[j, cuts]]
        reduced[:, j] = np.searchsorted(keep, bins[:, j], side="left")
        priorities[:, j, :len(keep)] = draws[:, j, :][:, keep]
        original[j] = -1
        original[j, :len(keep)] = j*K+keep
    return reduced, priorities, original.ravel()


@njit(cache=True)
def _selections(bins, g, xi, draws, mode, qmax, admitted, feasible):
    """Evaluate the same fixed state for each realization, with no resampling of y."""
    ids = np.arange(len(g), dtype=np.int64)
    h = np.full(len(g), .25)
    codes = np.full(len(xi), -1, dtype=np.int64)
    regret = np.zeros(len(xi))
    for r in range(1 if mode == PLAIN else len(xi)):
        j, b, q, priority, top, count, n, _, _ = select(
            bins, ids, g, h, xi[r], K, mode, EPS, TAU, L2, NMIN, HMIN, draws[r])
        if top != qmax or count != admitted or n != feasible:
            raise ValueError("Kernel disagrees with direct partition enumeration")
        if (j >= 0) != (top > 0.) or q != priority or not (1.-EPS)*top <= q <= top:
            raise ValueError("Invalid kernel winner")
        if j >= 0:
            codes[r] = j*K+b
            regret[r] = top-q
    if mode == PLAIN:
        codes[:] = codes[0]
        regret[:] = regret[0]
    return codes, regret


def _measures(parts, code, regret, compact, other_regret):
    if parts.qmax == 0.:
        if np.any(code >= 0) or np.any(compact >= 0):
            raise ValueError("No branch should split")
        raw, grouped, unique, grouped_unique = [np.zeros(len(code), bool)]*4
    else:
        if np.any(code < 0) or np.any(compact < 0):
            raise ValueError("Unexpected stopped root")
        if not (parts.admitted[code].all() and parts.admitted[compact].all()):
            raise ValueError("Winner outside the ordinary gate")
        if not np.array_equal(compact, parts.representative[compact]):
            raise ValueError("A removed duplicate was selected")
        raw, unique = parts.member[code], parts.member[compact]
        grouped = parts.family_group[parts.representative[code]]
        grouped_unique = parts.family_group[compact]
    return dict(p_group=grouped.mean(), p_group_unique=grouped_unique.mean(),
                p_id=raw.mean(), p_id_unique=unique.mean(),
                regret=regret.mean(), regret_unique=other_regret.mean(),
                changed_group=np.mean(parts.representative[code] != parts.representative[compact]),
                changed_id=np.mean(code != compact),
                p_excess=grouped.mean()-grouped_unique.mean())

def root_rows(scenario, rep):
    """Emit one aggregate per method and design, pairing all draws at this root."""
    base, y, target = _root(scenario, rep)
    g = .5-y.astype(float)
    xi = _rng(scenario, rep, 2).standard_normal((DRAWS, N))
    noise = _rng(scenario, rep, 3).standard_normal((DRAWS, base.shape[1]+max(COPIES)-1, K))
    reference = {}
    for redraw, copies, bins, family, changed in _designs(scenario, rep, base, target):
        draws = np.ascontiguousarray(noise[:, :bins.shape[1], :])
        parts = _partitions(bins, y, family)
        reduced, unique_draws, mapping = _collapse(bins, draws, parts)
        admitted = np.flatnonzero(parts.admitted)
        roots = np.unique(parts.representative[admitted])
        state = dict(scenario=scenario, rep=rep, redraw=redraw, copies=copies,
                     target=target, changed_cells=changed,
                     sha256=sha256(y.tobytes()+bins.tobytes()).hexdigest(),
                     qmax=parts.qmax, feasible=parts.feasible, unique=parts.unique,
                     admitted=len(admitted), admitted_unique=len(roots),
                     admitted_duplicates=len(admitted)-len(roots),
                     admitted_family=int(parts.member[admitted].sum()),
                     admitted_added=int((admitted >= base.shape[1]*K).sum()),
                     admitted_family_groups=int(parts.family_group[roots].sum()))
        for method in METHODS:
            mode = MODES.index(method)
            codes, regret = _selections(bins, g, xi, draws, mode, parts.qmax,
                                        len(admitted), parts.feasible)
            if reduced is bins:
                compact, other = codes, regret
            else:
                ids, other = _selections(reduced, g, xi, unique_draws, mode, parts.qmax,
                                         len(roots), parts.unique)
                compact = np.where(ids >= 0, mapping[ids], -1)
            measures = _measures(parts, codes, regret, compact, other)
            if copies == 1:
                reference[method] = measures["p_group"]
            yield dict(**state, method=method, draws=DRAWS if mode != PLAIN else 1,
                       **measures, delta_vs_one=measures["p_group"]-reference[method])


FIELDS = ("qmax", "feasible", "unique", "admitted", "admitted_unique", "admitted_duplicates",
          "admitted_family", "admitted_added", "admitted_family_groups", "changed_cells",
          "p_group", "p_group_unique", "p_id", "p_id_unique", "regret", "regret_unique",
          "changed_group", "changed_id", "p_excess", "delta_vs_one")


def summarize(rows):
    """Equal weight per root. MCSE is the standard error across the 64 root means."""
    groups = {}
    for row in rows:
        key = (row["scenario"], float(row["redraw"]), int(row["copies"]), row["method"])
        rep = int(row["rep"])
        group = groups.setdefault(key, {})
        if rep in group:
            raise ValueError("Duplicate root")
        group[rep] = row
    expected = {(s, f, m, method) for s, f in (("null", 0.), ("null", .05), ("tie", 0.))
                for m in COPIES for method in METHODS}
    if set(groups) != expected:
        raise ValueError("Incomplete design")
    result = []
    for key in sorted(groups):
        scenario, redraw, copies, method = key
        group = groups[key]
        if set(group) != set(range(REPS)):
            raise ValueError("Incomplete roots")
        summary = dict(zip(KEYS, key, strict=True))
        summary.update(roots=REPS, draws_per_root=1 if method == "plain" else DRAWS)
        for field in FIELDS:
            v = np.array([group[i][field] for i in range(REPS)], dtype=float)
            if not np.isfinite(v).all():
                raise ValueError("Nonfinite aggregate")
            summary[field] = v.mean()
            summary[field+"_mcse"] = v.std(ddof=1)/np.sqrt(REPS)
        if scenario == "tie":
            half = method in ("plain", "shared", "quadratic")
            summary["p_group_theory"] = .5 if half else copies/(copies+1.)
            summary["p_group_unique_theory"] = .5
        else:
            summary["p_group_theory"] = summary["p_group_unique_theory"] = ""
        result.append(summary)
    return result


def _csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _check_design(rows):
    """Check exact invariants independent of random Monte Carlo deviations."""
    indexed = {}
    for row in rows:
        key = (row["scenario"], int(row["rep"]), float(row["redraw"]),
               int(row["copies"]), row["method"])
        indexed[key] = row
    for (scenario, rep, redraw, m, method), row in indexed.items():
        one = indexed[scenario, rep, redraw, 1, method]
        if float(row["delta_vs_one"]) != float(row["p_group"])-float(one["p_group"]):
            raise ValueError("Unpaired contrast")
        if m == 1 and scenario == "null":
            twin = indexed[scenario, rep, 0., 1, method]
            if any(row[k] != twin[k] for k in (*FIELDS, "sha256")):
                raise ValueError("No-copy controls must coincide")
        if redraw == 0.:
            if float(row["qmax"]) != float(one["qmax"]):
                raise ValueError("Exact duplication changed ordinary gain")
            if float(row["p_group_unique"]) != float(one["p_group_unique"]):
                raise ValueError("Exact duplication changed the collapsed decision")
            if method in ("plain", "shared", "quadratic") and float(row["delta_vs_one"]) != 0.:
                raise ValueError("Exact duplication changed a common-noise decision")
        if scenario == "tie":
            if (float(row["qmax"]) != 32./19. or int(row["admitted"]) != m+1
                    or int(row["admitted_unique"]) != 2 or int(row["admitted_family"]) != m
                    or int(row["admitted_added"]) != m-1 or int(row["target"]) != rep % 2
                    or float(row["regret"]) != 0. or float(row["regret_unique"]) != 0.):
                raise ValueError("Broken equal-gain construction")
            if method == "plain" and float(row["p_group"]) != float(rep % 2 == 0):
                raise ValueError("Broken deterministic tie order")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("--out", type=Path, default=Path("results/056"))
    args = parser.parse_args()
    state, summary = args.out / STATE_FILE, args.out / SUMMARY_FILE
    if args.action == "run":
        if state.exists() or summary.exists():
            raise FileExistsError("Use a directory without previous multiplicity files")
        rows = [r for s in SCENARIOS for i in range(REPS) for r in root_rows(s, i)]
        totals = summarize(rows)
        _check_design(rows)
        args.out.mkdir(parents=True, exist_ok=True)
        with state.open("xb") as file:
            file.write(gzip.compress(_csv(rows), compresslevel=9, mtime=0))
        with summary.open("xb") as file:
            file.write(_csv(totals))
    else:
        with gzip.open(state, "rt", encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        totals = summarize(rows)
        _check_design(rows)
        if _csv(totals) != summary.read_bytes():
            raise ValueError("Saved summary differs from state-level recomputation")
    print(f"{len(rows)} state rows, {len(totals)} summaries")


if __name__ == "__main__":
    main()
