"""Reconcile raw predictions with the recorded numerical results."""

import csv
import json

import numpy as np

from .instability import METHODS, panels
from .metrics import evaluate, recall, summarize


def verify_panels(config, out, record):
    if record["scores_sha256"] != record["files"]["scores.csv"]:
        raise ValueError("CSV hash disagreement")
    rows = evaluate(config, out / "scores.csv")
    summary = summarize(config, rows)
    if (out / "summary.json").exists():
        if json.loads((out / "summary.json").read_bytes()) != summary:
            raise ValueError("Incorrect stored primary summary")
    if (out / "episteme-receipt.json").exists():
        receipt = json.loads((out / "episteme-receipt.json").read_bytes())
        link = receipt["details"]
        if (receipt["verify"] != "matched" or not receipt["export_verified"]
                or link["cohorts"] != len(panels(config))
                or link["rows"] != config["queries"] * len(panels(config))
                or any(link[k] != record[k] for k in ("scores_sha256", "protocol_sha256"))):
            raise ValueError("Unexpected EpistemeOS receipt")
        for control in ("combined", "permuted"):
            np.testing.assert_allclose(link["full_minus_" + control],
                                       summary["full_minus"][control]["mean"], rtol=0, atol=1e-14)
    # Check every instability target against the saved logits from 30 refits.
    with (out / "scores.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        next(reader)
        for world, n, rep in panels(config):
            path = out / "panels" / f"{world}-{n}-{rep}.npz"
            with np.load(path, allow_pickle=False) as data:
                for key in ("ref_a", "ref_b"):
                    matrix = data[key]
                    if (matrix.shape != (config["refits"], config["queries"])
                            or not np.isfinite(matrix).all()):
                        raise ValueError(f"Bad reference distribution in {path}")
                actual = np.asarray([next(reader)[4:] for _ in range(config["queries"])], float)
                expected = np.column_stack([np.std(data["ref_b"], axis=0, ddof=1),
                                            *[data[name] for name in METHODS]])
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)


def verify_public(config, out, record):
    from .public import _METHODS, _load, _split

    saved = record["outcome"]
    with (out / "public_rows.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    with (out / "public_replicates.csv").open(newline="", encoding="utf-8") as file:
        runs = list(csv.DictReader(file))
    n = config["queries"]
    if (set(saved["recall"]) != set(_METHODS) or saved["replicates"] != len(runs)
            or len(runs) != config["replicates"] or len(rows) != n * len(runs)
            or len(rows) != saved["rows"]):
        raise ValueError("Incomplete pilot")
    _, _, ids = _load(config)
    seeds = np.random.SeedSequence(config["seed"]).spawn(len(runs))
    values = {name: [] for name in saved["recall"]}
    for r, group in enumerate(runs):
        batch = rows[r*n:(r+1)*n]
        if int(group["replicate"]) != r or any(int(row["replicate"]) != r for row in batch):
            raise ValueError("Incorrect pilot split")
        *_, query_ids = _split(len(ids), config["n_train"], n, seeds[r].spawn(1)[0])
        if ([int(x["row"]) for x in batch] != list(range(n))
                or [int(x["source_row"]) for x in batch] != ids[query_ids].tolist()):
            raise ValueError("Incorrect public data row assignment")
        for name, result in values.items():
            rate = recall([float(x["instability"]) for x in batch],
                          [float(x[name]) for x in batch])
            np.testing.assert_allclose(rate, float(group[name]), rtol=0, atol=1e-14)
            result.append(rate)
        np.testing.assert_allclose(float(group["gain"]), values["leaves"][-1] - values["distance"][-1])
    for key, recalls in values.items():
        np.testing.assert_allclose(np.mean(recalls), saved["recall"][key])
    gain = np.subtract(values["leaves"], values["distance"])
    np.testing.assert_allclose(gain.mean(), saved["gain"])
    if (gain > 0).sum() != saved["wins"]:
        raise ValueError("Mismatch in wins")
