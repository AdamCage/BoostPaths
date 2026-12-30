"""Check the offline page without a fitted model, a browser or long-horizon runs."""
from copy import deepcopy
from html.parser import HTMLParser
import json
import unittest

from research.horizon244 import demo


def _trial(curve, slot, cap):
    return dict(params=dict(max_depth=6 + slot, learning_rate=.1, n_estimators=cap),
                curve=curve, rounds=curve.index(min(curve)) + 1,
                evaluated=len(curve), loss=min(curve))


def _fit(cap):
    # The second trial improves after the earlier limit and overtakes the first.
    first = [.8 - i / 2000 for i in range(384)] + [.65] * (0 if cap == 384 else 50)
    second = [.8 - i / 2500 for i in range(cap)]
    trials = [_trial(first, 0, cap), _trial(second, 1, cap)]
    selected = 0 if cap == 384 else 1
    details = dict(trials=trials, indices=[selected], rounds=[trials[selected]["rounds"]])
    return dict(logloss=.3 + selected * .01, brier=.12, auc=.79, details=details)


class TestHorizonDemo(unittest.TestCase):
    def setUp(self):
        self.old = _fit(384)
        self.new = _fit(1536)

    def test_new_validation_winner_despite_worse_test_loss(self):
        data = demo._compare(self.old, self.new)
        self.assertEqual([x["pick"] for x in data["runs"]], [0, 1])
        self.assertEqual([x["steps"] for x in data["runs"]], [384, 1536])
        self.assertGreater(data["runs"][1]["logloss"], data["runs"][0]["logloss"])
        self.assertEqual([len(x["curve"]) for x in data["trials"]], [434, 1536])

    def test_unchanged_early_stop_and_first_tie(self):
        curve = [.6, .5] + [.5] * 50
        for r, cap in zip([self.old, self.new], [384, 1536]):
            r["details"] = dict(trials=[_trial(curve, i, cap) for i in range(2)],
                                indices=[0], rounds=[2])
        self.assertEqual(demo._compare(self.old, self.new)["runs"][0]["steps"], 2)
        self.new["details"]["indices"] = [1]
        with self.assertRaises(ValueError):
            demo._compare(self.old, self.new)

    def test_changed_prefix_parameters_or_winner(self):
        for edit in [
            lambda t: t["curve"].__setitem__(0, .7999),
            lambda t: t["params"].update(max_depth=9),
            lambda t: t["params"].update(n_estimators=384),
            lambda t: t.update(rounds=100),
            lambda t: t.update(evaluated=512),
            lambda t: t["curve"].__setitem__(600, float("nan")),
        ]:
            row = deepcopy(self.new)
            edit(row["details"]["trials"][1])
            with self.assertRaises(ValueError):
                demo._compare(self.old, row)

    def test_reject_changed_split(self):
        key = "year", 243011, "canopy"
        with self.assertRaisesRegex(ValueError, "Changed split"):
            demo._collect({key: dict(meta={"split_hash": "x"})},
                          {key: dict(meta={"split_hash": "y"})})

    def test_offline_payload_round_trip(self):
        class Tags(HTMLParser):
            def handle_starttag(parser, tag, attrs):
                self.assertFalse({"src", "href"}.intersection(dict(attrs)))

        data = dict(trials=demo._compare(self.old, self.new), label="</script>")
        encoded = demo._page(data)
        self.assertEqual(encoded, demo._page(data))
        page = encoded.decode()
        Tags().feed(page)
        self.assertEqual(json.loads(page.split('id="panel">')[1].split("</script>")[0]), data)
