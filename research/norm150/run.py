"""150. Exact squared infinity-to-two Shapley norms for one through eight players."""
import argparse
import gzip
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path


OUT = Path("results/150")
DIMS = tuple(range(1, 9))
SOURCES = ("research/norm150/plan.md", "research/norm150/run.py", "tests/test_norm150.py")


def full_set(d):
    if type(d) is not int or d not in DIMS:
        raise ValueError("Expected 1 to 8 players")
    return (1 << d) - 1


def bits(mask):
    """Indices of the set bits, lowest first."""
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask -= low


def by_closure(d):
    """Generate bitsets of positive proper coalitions by direct implications."""
    full = full_set(d)
    if d == 1:
        yield 0
        return
    proper = (1 << full) - 2
    shifts = [0] * full
    partners = [0] * full
    for a in range(1, full):
        for i in range(d - 1):
            if (a >> i) & 3 == 1:
                shifts[a] |= 1 << (a ^ (3 << i))
        for b in range(1, full):
            if b != full ^ a and (not (a & b) or a | b == full):
                partners[a] |= 1 << b

    def visit(positive, negative, pending):
        while pending:
            bit = pending & -pending
            a = bit.bit_length() - 1
            if bit & negative:
                return
            positive |= bit
            negative |= 1 << (full ^ a)
            pending |= shifts[a]
            for b in bits(partners[a] & positive):
                pending |= 1 << ((a & b) or (a | b))
            pending &= ~positive
        remaining = proper ^ (positive | negative)
        if not remaining:
            yield positive
            return
        a = (remaining & -remaining).bit_length() - 1
        yield from visit(positive, negative, 1 << a)
        yield from visit(positive, negative, 1 << (full ^ a))

    # Largest coordinate positive, smallest negative.
    yield from visit(0, 0, (1 << (1 << (d - 1))) | (1 << (full ^ 1)))


def forbidden_patterns(d):
    """Forbid right-to-left inversions and monochromatic three-block partitions."""
    full = full_set(d)
    rules = set()
    for i, j in itertools.combinations(range(d), 2):
        left, right = 1 << i, 1 << j
        for rest in range(full):
            if not rest & (left | right):
                a, b = rest | left, rest | right
                rules.add((1 << a) | (1 << (full - b)))
    for labels in itertools.product(range(3), repeat=d):
        if len(set(labels)) < 3:
            continue
        blocks = [sum(1 << i for i, t in enumerate(labels) if t == k) for k in range(3)]
        rules.add(sum(1 << a for a in blocks))
        rules.add(sum(1 << (full - a) for a in blocks))
    return sorted(rules)


def by_clauses(d):
    """Independent enumeration. Bit j tracks the j-th forbidden pattern."""
    full = full_set(d)
    rules = forbidden_patterns(d)
    hits = [0] * full
    counts = [0] * 4
    for i, pattern in enumerate(rules):
        counts[pattern.bit_count()] |= 1 << i
        for a in bits(pattern):
            hits[a] |= 1 << i

    # A two-player shift can be a unit forbidden pattern.
    first = [full - (rules[i].bit_length() - 1) for i in bits(counts[1])]
    if d > 1:
        first += [full - 1, (full + 1) // 2]

    def search(pos, neg, todo, one, two, three):
        while todo:
            a = todo.pop()
            if pos >> a & 1:
                continue
            hit = hits[a]
            if neg >> a & 1 or one & hit:
                return
            pos |= 1 << a
            neg |= 1 << (full - a)
            satisfied = hits[full - a]
            unchanged = ~(hit | satisfied)
            new_units = two & hit
            one = (one & ~satisfied) | new_units
            two = (two & unchanged) | (three & hit)
            three &= unchanged
            for i in bits(new_units):
                last = rules[i] & ~pos
                todo.append(full - (last.bit_length() - 1))
        unassigned = ((1 << full) - 2) & ~(pos | neg)
        if not unassigned:
            yield pos
            return
        a = unassigned.bit_length() - 1
        for choice in (a, full - a):
            yield from search(pos, neg, [choice], one, two, three)

    yield from search(0, 0, first, *counts[1:])


def column_table(d):
    """Column a of d! times the map. Endpoints included."""
    full = full_set(d)
    table = []
    for a in range(full + 1):
        k = a.bit_count()
        table.append(tuple(math.factorial(k - 1)*math.factorial(d - k) if a >> i & 1
                           else -math.factorial(k)*math.factorial(d - k - 1)
                           for i in range(d)))
    return table


def marginal_table(d):
    """Every directed edge, weighted by the number of permutations using it."""
    full = full_set(d)
    return [[(a, a + (1 << i), math.factorial(d) // (d*math.comb(d - 1, a.bit_count())))
             for a in range(full) if not a >> i & 1] for i in range(d)]


def marginals(game, edges):
    return tuple(sum((game[b] - game[a])*weight for a, b, weight in row) for row in edges)


def summarize(d, families):
    full = full_set(d)
    columns, edges = column_table(d), marginal_table(d)
    scale = math.factorial(d)
    best, count, winner, vector = -1, 0, None, None
    for pos in families:
        # Empty and full coalition signs fixed at -1 and +1.
        game = [-1] + [1 if pos >> a & 1 else -1 for a in range(1, full)] + [1]
        # A constant game vanishes, so add twice the positive columns.
        positive = [columns[a] for a in bits(pos)] + [columns[full]]
        value = tuple(2*sum(col) for col in zip(*positive, strict=True))
        if sum(value) != 2*scale or value != marginals(game, edges):
            raise ValueError("Shapley calculations disagree")
        sq = sum(v*v for v in value)
        if sq > best:
            best, count, winner, vector = sq, 0, pos, value
        if sq == best:
            count += 1
    if not count:
        raise ValueError("No maximizing game")
    squared = Fraction(best, scale**2)
    return dict(d=d, families=len(families), maximizers=count, witness=hex(winner),
                scale=scale, scaled_phi=list(vector), squared=str(squared))


def checked(d, families, replay=False):
    other = sorted(by_clauses(d))
    if families != other or len(set(other)) != len(other):
        raise ValueError(f"Incorrect or repeated families at d={d}")
    if replay and families != sorted(by_closure(d)):
        raise ValueError(f"Changed closure search at d={d}")
    return summarize(d, families)


def signature():
    files = {f: hashlib.sha256(Path(f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
             for f in SOURCES}
    return dict(dimensions=list(DIMS), files=files, arithmetic="integer",
                target="unrestricted Shapley infinity to two, squared")


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()


def execute(out, freeze=False, build=False, replay=False):
    protocol = out / "protocol.json"
    archive = out / "games.csv.gz"
    results = out / "norms.json"
    stamp = encoded(signature())
    if freeze:
        out.mkdir(parents=True, exist_ok=True)
        with protocol.open("xb") as file:
            file.write(stamp)
        return
    if protocol.read_bytes() != stamp:
        raise ValueError("Changed inputs")
    if build:
        if archive.exists() or results.exists():
            raise FileExistsError("Use --replay to verify an existing archive")
        data = {d: sorted(by_closure(d)) for d in DIMS}
    else:
        data = {d: [] for d in DIMS}
        raw = gzip.decompress(archive.read_bytes())
        for line in raw.splitlines()[1:]:
            dimension, game = line.split(b",")
            data[int(dimension)].append(int(game, 16))
    records = [checked(d, data[d], replay) for d in DIMS]
    csv = ("d,positive_proper_subsets_hex\n" + "".join(
        f"{d},{hex(p)}\n" for d in DIMS for p in data[d])).encode()
    summary = encoded(dict(games_csv_sha256=hashlib.sha256(csv).hexdigest(), records=records))
    if encoded(signature()) != stamp:
        raise ValueError("Sources changed during verification")
    if build:
        with archive.open("xb") as file:
            file.write(gzip.compress(csv, mtime=0))
        with results.open("xb") as file:
            file.write(summary)
    if gzip.decompress(archive.read_bytes()) != csv or results.read_bytes() != summary:
        raise ValueError("Changed certificate")
    for r in records:
        print(f"d={r['d']} families={r['families']} squared={r['squared']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for action in ("freeze", "build", "replay"):
        mode.add_argument("--" + action, action="store_true")
    parser.add_argument("--workers", type=int, choices=[1], default=1)
    args = parser.parse_args()
    execute(OUT, args.freeze, args.build, args.replay)
