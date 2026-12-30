"""Checks on retained results. These need neither network access nor a fit."""
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from research.time073 import verify, viewer


def test_paired_record_counts_and_means():
    for series in verify.SERIES:
        verify.check(series)
    verify.check("072", challenge=True)


def test_registered_sources_match_external_run():
    protocol = json.loads(Path("results/074/protocol.json").read_text())
    assert len(protocol["tasks"]) == 25
    assert protocol["seeds"] == [74011, 74012, 74013]
    for path, digest in protocol["files"].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == digest


def test_all_panels_use_unrounded_wins():
    assert len(viewer.PANELS) == 9
    assert viewer.build() == viewer.OUTPUT.read_bytes()


def test_fresh_label_event_exhaustive():
    """Enumerate possible labels and compare the selected lower bound to true risk."""
    b = np.array([3.5, 0, -0.5, 2, 0.1, -2.0, 0.1, 0.4])
    p = np.array([0.05, 0.8, 0.35, 0.03, 0.99, 0.97, 0.7, 0.92])
    d = np.array([p - expit(b), np.linspace(-1, 1, len(b))])
    c = 0.5 * np.linalg.norm(d, axis=1) * np.sqrt(2 * np.log(2 * len(d) / 0.05))
    q = np.divide(np.tanh(b / 2), 2 * b, out=np.full_like(b, 0.25), where=b != 0)
    v = (d**2) @ q
    def loss(z):
        return (np.logaddexp(0, z) - p * z).sum()
    failure = 0.0
    replaced = 0
    for labels in product([0., 1.], repeat=len(p)):
        y = np.array(labels)
        if np.any(abs(d @ (y - p)) > c):
            failure += np.prod(np.where(y, p, 1 - p))
            continue
        net = d @ (y - expit(b)) - c
        s = np.clip(net / v, 0, 1)
        rule = s * net - s**2 * v / 2
        j = np.argmax(rule)
        replaced += rule[j] > 0
        assert loss(b) - loss(b + s[j] * d[j]) >= rule[j] - 1e-12
    assert failure <= 0.05 and replaced > 0


def test_step_summary():
    with Path("results/075/trial.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 480
    strict = [r for r in rows if r["policy"] == "hoeffding"]
    assert len(strict) == 120
    for r in strict:
        assert float(r["worse"]) <= float(r["violate"]) <= 1 - float(r["coverage"])
    assert sum(int(r["reps"]) for r in strict) == 122880
