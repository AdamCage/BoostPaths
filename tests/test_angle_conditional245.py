"""Exhaustive label and event couplings for the conditional root test, Python -BS."""
from collections import Counter
from decimal import Decimal as D, localcontext
from fractions import Fraction as Q
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations, combinations_with_replacement, product
from math import log
from pathlib import Path
import unittest


_PATH = Path(__file__).resolve().parents[1] / "src/boostpaths/angle_paths/conditional.py"
_SPEC = spec_from_file_location("angle_conditional_test_module", _PATH)
root = module_from_spec(_SPEC)
_SPEC.loader.exec_module(root)

MODES = ("angle", "flat", "residual")
A = (0,)*7 + (1,)*7
B = (3, 3, 2, 1, 2, 0, 1, 1, 0, 2, 0, 2, 0, 2)
C = (3, 3, 2, 1, 0, 2, 2, 1, 1, 2, 3, 2, 0, 2)
Y = (0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0)
TOL = D("1e-55")


def _decimal(q):
    return D(q.numerator)/D(q.denominator)


def _value(level):
    return _decimal(level.offset) + _decimal(level.radicand).sqrt()


def _bits(values):
    return sum(int(z) << i for i, z in enumerate(values))


def _assignments(a, y):
    # Each choice identifies actual row positions, including within-bin ties.
    choices = []
    for arm in (0, 1):
        indices = [i for i, side in enumerate(a) if arm == side]
        choices.append(combinations(indices, sum(y[i] for i in indices)))
    for left, right in product(*choices):
        yield sum(1 << i for i in left+right)


def _center(mask, n):
    # Integer vector n times the centered split. Working h is constant.
    return [n*((mask >> i) & 1)-mask.bit_count() for i in range(n)]


def _fee(mode, x, z, h, reg):
    """Direct projector difference. Compress only identical matrix rows."""
    if mode == "flat":
        return D(1)
    n = len(x)
    ax = h/(h*sum(v*v for v in x)+n*n*reg)
    bz = h/(h*sum(v*v for v in z)+n*n*reg)
    cells = Counter(zip(x, z))
    if mode == "angle":
        # Trace and squared Frobenius norm recover both nonzero eigenvalues.
        trace = sum(k*(bz*b*b-ax*a*a) for (a, b), k in cells.items())
        frob = sum(j*k*(bz*b*d-ax*a*c)**2 for (a, b), j in cells.items()
                   for (c, d), k in cells.items())
        return (_decimal(trace) + _decimal(2*frob-trace**2).sqrt())/2
    # Maximize the actual quadratic along the anchor at fixed residual.
    xx, xz = sum(v*v for v in x), sum(v*w for v, w in zip(x, z))
    w = [xx*b-xz*a for a, b in zip(x, z)]

    def quadratic(t):
        v = [wi+t*xi for wi, xi in zip(w, x)]
        return (bz*sum(u*b for u, b in zip(v, z))**2
                - ax*sum(u*a for u, a in zip(v, x))**2)

    middle, plus, minus = quadratic(0), quadratic(1), quadratic(-1)
    linear, quad = (plus-minus)/2, (plus+minus)/2-middle
    return _decimal((middle-linear**2/(4*quad))/sum(v*v for v in w))


def _scanner(a, columns, y, mode, minimum, ridge, probability):
    """Enumerate eligible predicates and tabulate gains for all label counts."""
    n, total = len(y), sum(y)
    p = Q(total, n) if probability is None else Q(probability)
    h = p*(1-p)
    anchor, full = _bits(a), (1 << n)-1
    x = _center(anchor, n)

    def scores(mask):
        v = _center(mask, n)
        den = h*sum(b*b for b in v) + n*n*ridge
        size = mask.bit_count()
        return [Q((n*k-total*size)**2)/den for k in range(size+1)]

    base = scores(anchor)[(_bits(y) & anchor).bit_count()]

    def eligible(mask):
        return minimum <= mask.bit_count() <= n-minimum

    rules = []
    for column in columns:
        axes, gates = {}, {}
        for cut in sorted(set(column))[:-1]:
            c = _bits(i > cut for i in column)
            if eligible(c):
                axes[c] = scores(c)
            # A cut ineligible as a standalone axis may still make a valid gate.
            corners = [u & v for u in (anchor, full ^ anchor) for v in (c, full ^ c)]
            for b in corners + [anchor ^ c]:
                if not eligible(b) or b in (anchor, full ^ anchor) or b in gates:
                    continue
                fee = _fee(mode, x, _center(b, n), h, ridge)
                gates[b] = [_decimal(max(Q(0), g-base))/fee for g in scores(b)]
        rules.append((axes, gates))

    def evaluate(mask):
        out = []
        for axes, gates in rules:
            if any(table[(mask & c).bit_count()] > base for c, table in axes.items()):
                out.append(None)
            else:
                out.append(max((table[(mask & c).bit_count()] for c, table in gates.items()),
                               default=D(0)))
        return out

    return evaluate


class ConditionalTests(unittest.TestCase):
    def setUp(self):
        ctx = localcontext()
        ctx.__enter__().prec = 85
        self.addCleanup(ctx.__exit__, None, None, None)

    def check_labels(self, a, cols, y, mode, minimum=2, ridge=2, probability=None):
        evaluate = _scanner(a, cols, y, mode, minimum, ridge, probability)
        observed = evaluate(_bits(y))
        self.assertNotIn(None, observed)
        level = max(observed)
        answer = root.root_test(a, cols, y, mode=mode, min_leaf=minimum,
                                l2=ridge, probability=probability)
        self.assertLess(abs(_value(answer.level)-level), TOL)
        table = [evaluate(mask) for mask in _assignments(a, y)]
        self.assertEqual(len(table), answer.assignments)
        for col, field in zip(zip(*table), answer.fields, strict=True):
            scores = [score for score in col if score is not None]
            self.assertEqual(len(scores), field.survive)
            self.assertEqual(sum(v+TOL >= level for v in scores), field.hit)
        selected = [max(row) for row in table if None not in row]
        tail = Q(sum(v+TOL >= level for v in selected), len(selected))
        self.assertLessEqual(answer.min_survive, len(selected))
        self.assertLessEqual(len(selected), answer.max_survive)
        self.assertLessEqual(answer.lower, tail)
        self.assertLessEqual(tail, answer.upper)
        if len(cols) == 1:
            self.assertEqual((answer.lower, answer.upper), (tail, tail))
        return answer, tail

    def test_exact_published_case_and_second_field(self):
        for mode in MODES:
            one, tail = self.check_labels(A, [B], Y, mode)
            self.assertEqual(one.assignments, 245)
            self.assertEqual(one.fields, (root.Field(199, 7),))
            self.assertEqual(tail, Q(7, 199))
            two, true_tail = self.check_labels(A, [B, C], Y, mode)
            self.assertEqual(true_tail, Q(9, 188))
            self.assertEqual((two.lower, two.upper), (Q(0), Q(3, 62)))

    def test_tied_axes_constant_field_and_repeated_orderings(self):
        for mode in MODES:
            cols = [B, tuple(10-3*v for v in B), A, (4,)*14]
            a, tail = self.check_labels(A, cols, Y, mode, ridge=Q(5, 3), probability=Q(2, 5))
            self.assertEqual(a.fields[0], a.fields[1])
            self.assertEqual(a.fields[2:], (root.Field(245, 0),)*2)
            self.assertEqual(tail, Q(a.fields[0].hit, a.fields[0].survive))
            zero, _ = self.check_labels(A, [A, (0,)*14], Y, mode)
            self.assertEqual((zero.level, zero.lower, zero.upper), (root.ZERO, 1, 1))
            with self.assertRaisesRegex(ValueError, "lost"):
                root.root_test(A, [B, Y], Y, mode=mode, min_leaf=2)

    def test_every_labelling_of_an_unbalanced_small_design(self):
        a = (0, 1, 0, 1, 1, 0, 1)
        columns = [(1, 1, 1, 0, 2, 0, 0), (2, 0, 1, 1, 1, 2, 0)]
        y = (0, 1, 1, 0, 1, 0, 1)
        for mode in MODES:
            scan = _scanner(a, columns, y, mode, 2, 2, None)
            rejected, accepted = 0, 0
            for mask in _assignments(a, y):
                labels = tuple((mask >> i) & 1 for i in range(len(a)))
                if None in scan(mask):
                    with self.assertRaisesRegex(ValueError, "lost"):
                        root.root_test(a, columns, labels, min_leaf=2, mode=mode)
                    rejected += 1
                else:
                    self.check_labels(a, columns, labels, mode)
                    accepted += 1
            self.assertGreater(min(rejected, accepted), 0)

    def test_sharp_envelope_over_every_coupling_of_event_counts(self):
        for size, width in ((4, 2), (3, 3)):
            # Each assignment is rejected, retained below, or retained at/above.
            events = list(product(range(3), repeat=size))
            grouped = {}
            for columns in product(events, repeat=width):
                selected = [row for row in zip(*columns) if min(row) >= 1]
                if not selected:
                    continue
                fields = tuple(root.Field(size-c.count(0), c.count(2)) for c in columns)
                tail = Q(sum(2 in row for row in selected), len(selected))
                grouped.setdefault(fields, []).append((len(selected), tail))
            for fields, pairs in grouped.items():
                r = root.envelope(root.Level(Q(1), Q(0)), size, fields)
                counts, tails = zip(*pairs)
                self.assertEqual((r.min_survive, r.max_survive), (min(counts), max(counts)))
                self.assertEqual((r.lower, r.upper), (min(tails), max(tails)))

    def test_exact_surd_order_at_equality_and_below_float_resolution(self):
        one = root.Level(Q(1), Q(0))
        self.assertEqual(root.Level(Q(-4), Q(25)), one)
        self.assertEqual(root.Level(Q(-8), Q(64)), root.ZERO)
        self.assertLess(root.Level(Q(-8), Q(63)), root.ZERO)
        self.assertLess(root.Level(Q(-5), Q(2)), root.Level(Q(-1), Q(1)))
        self.assertLess(one, root.Level(Q(0), Q(1)+Q(1, 10**60)))
        levels = [root.Level(Q(i, 3), Q(j, 7))
                  for i, j in product(range(-4, 5), (0, 2, 5, 9))]
        self.assertEqual(sorted(levels), sorted(levels, key=_value))

    def test_marker_formula_and_exhaustive_joint_tail(self):
        for n in (4, 5, 6):
            a = (0,)*n + (1,)*n
            cols = [tuple(int(i % n == j) for i in range(2*n)) for j in range(n)]
            for low, high in combinations_with_replacement(range(n+1), 2):
                if low+high in (0, 2*n):
                    continue
                for flip in (False, True):
                    if flip and (not low or high == n):
                        continue
                    left = [int(i < low) for i in range(n)]
                    right = [int(i < high) for i in range(n)]
                    if flip:
                        right[0], right[-1] = 0, 1
                    for mode in MODES:
                        r, exact = self.check_labels(a, cols, left+right, mode, minimum=3)
                        level, tail = root.paired_markers(n, low, high, flip, mode=mode, min_leaf=3)
                        self.assertEqual(r.level, level)
                        self.assertEqual(tail, exact)

    def test_512_pair_case_without_dynamic_programming(self):
        n, low, high = 512, 154, 358
        # Representatives of the four possible label pairs (1,0), (1,1), (0,1), (0,0).
        a = (0,)*n + (1,)*n
        left, right = [int(i < low) for i in range(n)], [int(i < high) for i in range(n)]
        right[0], right[-1] = 0, 1
        cols = [tuple(int(i % n == j) for i in range(2*n)) for j in (0, 1, low, high)]
        # Given low, the chance that all its successes are also on the high
        # side is a product of sampling-without-replacement probabilities.
        no_flip = Q(1)
        for j in range(low):
            no_flip *= Q(high-j, n-j)
        for mode in MODES:
            scan = _scanner(a, cols, left+right, mode, 16, 3, None)
            actual = max(scan(_bits(left+right)))
            level, tail = root.paired_markers(n, low, high, True, mode=mode, l2=3)
            self.assertLess(abs(actual-_value(level)), TOL)
            self.assertEqual(tail, 1-no_flip)
            self.assertEqual(float(level) > 2*log(5*n), mode == "angle")

    def test_invalid_inputs(self):
        for kw in (dict(mode="other"), dict(l2=0), dict(min_leaf=8), dict(probability=0)):
            with self.assertRaises(ValueError):
                root.root_test(A, [B], Y, **dict({"min_leaf": 2}, **kw))
        for columns in ([], [B[:-1]], [[.5]*14]):
            with self.assertRaises(ValueError):
                root.root_test(A, columns, Y, min_leaf=2)
        for args in ((4, 0, 1, True), (4, 1, 4, True), (4, 3, 1, False), (4, 1, 3, 1)):
            with self.assertRaises(ValueError):
                root.paired_markers(*args, min_leaf=3)


if __name__ == "__main__":
    unittest.main()
