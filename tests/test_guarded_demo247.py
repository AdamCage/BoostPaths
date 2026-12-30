"""Synthetic-only checks of the standalone comparison page."""
import json
import re
import sys
from types import SimpleNamespace

import pytest

from research.guarded247 import demo


def fixture(size=6):
    def run(i, j, m):
        baseline = .45 + i * .002 + ((i*m + 5*j + m) % 7) * .001
        pools = {}
        for u, rule in enumerate(demo.ledger.RULES):
            effect = .0001 * u * ((i+j+m) % 5 - 2)
            pools[rule] = dict(weights=[1, 0, 0] if not u else [.4, .25, .35],
                               loss=baseline+effect, brier=.1+effect, auc=.8-effect,
                               clean=-.002*u, worst=-.001*u)
        display = {r: dict(frac=.25-.01*m, fixed10=.75+.02*j)
                   for r in demo.ledger.DISPLAY}
        return dict(pools=pools, display=display, k=3+j)
    return {f"demo{i:02d}": dict(width=16, fields=10, n=[[800+i*100-j, 200+j, 500+i*100] for j in range(3)],
                                 models={m: [run(i, j, z) for j in range(3)]
                                         for z, m in enumerate(demo.ledger.MODES)})
            for i in range(size)}


def payload(page):
    return json.loads(page.split(b'<script id="payload" type="application/json">')[1].split(b'</script>')[0])


def test_standalone_order_and_metrics():
    d = fixture()
    b = demo.render(d)
    assert b == demo.render(dict(reversed(list(d.items()))))
    html = b.decode('utf-8')
    assert html.startswith('<!doctype html>') and html.endswith('</html>\n')
    assert 'Холма' in html and 'Устойчивые тройки' in html and '@@DATA@@' not in html
    assert not re.search(r'https?:|\bsrc=|\bfetch\(|\bimport\(', html)
    ids = set(re.findall(r' id="(\w+)"', html))
    assert set(re.findall(r"\$\('(\w+)'\)", html)) <= ids
    data = payload(b)
    assert data["panel"] == d
    assert data["rules"] == list(demo.ledger.RULES)
    assert data["methods"] == list(demo.ledger.MODES)
    assert data["display"] == ["first", "guard"]
    assert [(p["model"], p["rule"]) for p in data["main"]] == [
        (m, "first") for m in demo.ledger.LIBS]
    assert {(p["model"], p["rule"]) for p in data["secondary"]} == {
        *((m, r) for m in demo.ledger.LIBS for r in ("guard", "best")),
        ("flat", "first"), ("flat", "best")}


def test_one_vote_per_source_and_exact_holm():
    d = fixture(10)
    for i, obj in enumerate(d.values()):
        for name, count in zip(demo.ledger.LIBS, (10, 9, 8), strict=True):
            for j in range(3):
                obj["models"]["flat"][j]["pools"]["first"]["loss"] = .5
                # Flat loses two splits but wins their equal-split mean.
                loss = (.4, .4, .8)[j] if i < count else .3
                obj["models"][name][j]["pools"]["first"]["loss"] = loss
    main = payload(demo.render(d))["main"]
    assert [r["wins"] for r in main] == [10, 9, 8]
    assert [r["losses"] for r in main] == [0, 1, 2]
    assert [r["p"] for r in main] == pytest.approx([2/1024, 22/1024, 112/1024])
    assert [r["holm"] for r in main] == pytest.approx([6/1024, 44/1024, 112/1024])
    assert main[2]["delta"] == pytest.approx(.8*(-.1/3)+.2*.2)


def test_ties_and_all_negative_results():
    d = fixture(8)
    for obj in d.values():
        for m in demo.ledger.MODES:
            for run in obj["models"][m]:
                run["pools"]["first"]["loss"] = dict(catboost=.5+9e-13, lightgbm=.1,
                                                       xgboost=.2).get(m, .5)
    a, b, c = payload(demo.render(d))["main"]
    assert a["ties"] == 8 and a["p"] == a["holm"] == 1
    assert b["losses"] == c["losses"] == 8
    assert b["holm"] == c["holm"] == 6/256
    assert b["median"] == pytest.approx(.4)


def test_explanation_means_separate_rules_and_equal_weight_sources():
    d = fixture(2)
    for run in d["demo00"]["models"]["flat"]:
        run["display"]["guard"]["frac"] = 1.
    d["demo01"]["models"]["flat"][0]["display"]["guard"]["fixed10"] = 0.
    avg = payload(demo.render(d))["explanations"]
    assert avg["first"]["flat"]["frac"] == .25
    assert avg["guard"]["flat"]["frac"] == .625
    assert avg["guard"]["flat"]["fixed10"] == pytest.approx(.77-.75/6)
    assert avg["first"]["jump"]["fixed10"] == pytest.approx(.77)


@pytest.mark.parametrize("error", ["weight", "score", "missing", "extra", "script", "split", "display"])
def test_bad_input_rejected(error):
    d = fixture(1)
    run = d["demo00"]["models"]["flat"][0]
    if error == "weight":
        run["pools"]["guard"]["weights"][0] = .25
    if error == "score":
        run["pools"]["free"]["loss"] = float('nan')
    if error == "missing":
        del run["pools"]["hard"]
    if error == "extra":
        run["predictions"] = [0.]
    if error == "script":
        d["</script>"] = d.pop("demo00")
    if error == "split":
        d["demo00"]["models"]["jump"].pop()
    if error == "display":
        run["display"]["guard"]["fixed10"] = 1.01
    with pytest.raises(ValueError):
        demo.render(d)


def test_cli_create_once_and_verify_without_real_archive(monkeypatch, tmp_path):
    d = fixture()
    path = tmp_path / 'Review.html'
    monkeypatch.setitem(sys.modules, 'research.guarded247.tables', SimpleNamespace(interactive=lambda: d))
    monkeypatch.setattr(demo, 'OUTPUT', path)
    monkeypatch.setattr(sys, 'argv', ['demo.py', '--build'])
    demo.main()
    assert path.read_bytes() == demo.render(d)
    with pytest.raises(FileExistsError):
        demo.main()
    monkeypatch.setattr(sys, 'argv', ['demo.py'])
    demo.main()
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='differs'):
        demo.main()
