"""Information separation for fixed four-level columns in study 171."""
import numpy as np
import pytest

pytest.importorskip("numba")
from research.depth171.run import bound, design, entropy, coordinates, dictionary, kernel


def test_missing_one_bit_oracle():
    grid, roles, p, _ = design(171001)
    h = (entropy(.08)+entropy(.56))/2
    gate_missing = (entropy(.5)+entropy(.74))/2
    member_missing = (entropy(.32)+h)/2
    np.testing.assert_allclose(bound(p), member_missing)
    for j in range(5):
        flipped = np.arange(len(p)) ^ (1 << (2*j))
        risk = entropy((p+p[flipped])*.5).mean()
        np.testing.assert_allclose(risk, gate_missing if j == roles[0] else member_missing)
    assert h < member_missing < gate_missing


def test_any_one_proposal_uses_at_most_two_magnitude_bits():
    grid, _, p, _ = design(171002)
    sizes = np.full(5, 4)
    seen = set()
    for seed in range(12):
        tests = dictionary(np.arange(5), sizes, seed, "surface")[0]
        codes = kernel.features(grid, coordinates(sizes), np.arange(len(p)), tests)
        for code, row in zip(codes, tests, strict=True):
            seen.add(row[0])
            changes = [np.any(code != code[np.arange(len(p)) ^ (1 << (2*j))]) for j in range(5)]
            assert sum(changes) <= (0 if row[0] in (3, 4) else 2)
    assert seen == set(range(1, 9))
