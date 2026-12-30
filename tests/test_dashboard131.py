"""Contract of the offline 131/132 viewer, without model or data dependencies."""
from html.parser import HTMLParser
import re
import shutil

import pytest

from research.holdout131 import dashboard


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids
            self.ids.add(attrs["id"])
        if tag == "a":
            self.links.append(attrs["href"])
        assert "src" not in attrs


def test_offline_markup_and_control_targets():
    page = _Page()
    page.feed(dashboard.HTML)
    page.close()
    assert dashboard.HTML.count("@DATA@") == 1
    for link in page.links:
        if link.startswith("#"):
            assert link[1:] in page.ids
        else:
            assert ":" not in link and not link.startswith("/")
    targets = re.findall(r"(?:show|\$)\('([A-Za-z]+)'", dashboard.HTML)
    assert len(set(targets)) >= 15
    assert not set(targets) - page.ids


def test_repeated_task_model_rejected():
    row = {"task": "toy", "model": "adaptive"}
    with pytest.raises(ValueError, match="Duplicate method"):
        dashboard._index([row, row.copy()])


@pytest.fixture
def archives():
    if not all((dashboard.ROOT / s / "checksums.json").exists() for s in ("131", "132")):
        pytest.skip("Both completed public archives are required")


@pytest.mark.parametrize("series,table,key", [
    ("131", "effects", "high"), ("131", "native", "delta"),
    ("131", "strata", "loo_low"), ("132", "effects", "upper"),
])
def test_recheck_derived_values(archives, monkeypatch, series, table, key):
    read = dashboard._archive

    def altered(name, files):
        values = read(name, files)
        if name == series:
            values[table][0][key] += 0.01
        return values

    monkeypatch.setattr(dashboard, "_archive", altered)
    with pytest.raises(ValueError, match=f"Inconsistent {series}"):
        dashboard._data()


def test_published_viewer_matches_all_controls(archives):
    if not shutil.which("node"):
        pytest.skip("Node.js is needed to exercise the interactive controls")
    assert dashboard.render() == dashboard.DEST.read_bytes()
