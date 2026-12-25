import csv
from hashlib import sha256
from itertools import product
import json

import pytest

from boostpaths import penalty_explorer as report


def _mock(root, change=None):
    rows = {("052", "means.csv"): [], ("053", "means.csv"): [], ("053", "windows.csv"): []}
    for panel, n, mode, method in product((*report.SCENARIOS, *report.WINDOWS), report.SIZES,
                                          report.MODES, report.METHODS):
        windows = report.WINDOWS.get(panel)
        row = dict(source=panel if windows else "sim", horizon="real" if windows else panel,
                   n=n, mode=mode, method=method)
        row.update({name: .12 for name in report.FIELDS})
        row.update(rounds=80 if mode == "fixed" else 60, holdout_auc=.7)
        if windows:
            row["S"] = (windows-1) / 200
            for w in range(windows):
                rows["053", "windows.csv"].append({**row, "window": w, "S": w/100})
        rows["053" if windows else "052", "means.csv"].append(row)
    if change:
        change(rows["053", "windows.csv"])
    rows["052", "intervals.csv"] = [
        dict(contrast=k, delta=0, lower=-.01, upper=.01)
        for k in ("S", "D", "holdout_loss", "holdout_auc")]
    rows["053", "drift.csv"] = [
        dict(source=s, window=w, period="holdout", psi_mean=.1, rate_change=-.01)
        for s, count in report.WINDOWS.items() for w in range(count)]
    for stage in ("052", "053"):
        folder = root / stage
        folder.mkdir(parents=True)
        artifacts = {}
        for (s, name), items in rows.items():
            if stage != s:
                continue
            with (folder / name).open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, items[0])
                writer.writeheader()
                writer.writerows(items)
            artifacts[name] = sha256((folder / name).read_bytes()).hexdigest()
        (folder / "manifest.json").write_text(json.dumps(dict(stage=int(stage), artifacts=artifacts)))


def test_offline_report_includes_all_methods_and_windows(tmp_path):
    _mock(tmp_path)
    html = report.render(tmp_path).decode()
    payload = json.loads(html.split("const data = ")[1].split(";")[0])
    assert len(payload) == 168 and sum(map(len, payload.values())) == 1512
    assert payload["sba:1000:fixed:13"]["path"]["S"] == .13
    assert payload["prosper:5000:selected:all"]["sklearn"]["S"] == .005
    assert "__PENALTY_DATA__" not in html and "https://" not in html
    (tmp_path / "052/means.csv").write_bytes(b"edited")
    with pytest.raises(ValueError, match="manifest"):
        report.render(tmp_path)


@pytest.mark.parametrize(("change", "error"), [
    (lambda items: items.pop(), "Incomplete"),
    (lambda items: items.append(items[0]), "duplicate"),
    (lambda items: items[0].update(S=float("nan")), "Invalid measurements"),
    (lambda items: items[0].update(S=.15), "Inconsistent window mean"),
])
def test_corrupt_rows_are_rejected_even_with_matching_hashes(tmp_path, change, error):
    _mock(tmp_path, change)
    with pytest.raises(ValueError, match=error):
        report.collect(tmp_path)
