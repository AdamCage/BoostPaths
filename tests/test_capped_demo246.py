"""The offline budget report needs no models, journal or browser to test its data."""
import copy
import json
from math import fsum
import shutil
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, mock_open, patch

from research.capped246 import demo, ledger


def synthetic():
    """Mirrors ledger.schedule, including clock ties and retained incumbents."""
    panel = {}
    for j, t in enumerate(ledger.TASKS):
        paths = {}
        for m in ledger.POLICIES:
            k = ledger.MODES.index(ledger.mode(m))
            extra = {"global": 1, "relay": 2, "raw": 0}[ledger.kind(m)]
            steps = []
            one = two = leader = 0
            for i in range(1, ledger.N + 1):
                changed = i in (1, 3, 5, 6, 8, 11)
                if changed:
                    leader = i
                scale = (j + 1) * (1, 2, 4, 3, 6)[k]
                if i not in (2, 8):
                    one += scale * (6 + i % 4) + extra * int(changed)
                    two += scale * (6 + (i + 2) % 4) + extra * int(changed)
                val = .48 + j / 50 + k / 900 - leader / 380
                loss = .49 + j / 50 + ((j * (k + 1)) % 5 - 2) / 220 + k / 1200 - extra / 1300
                loss -= (leader % 6) / 720
                steps.append(dict(
                    used=i, winner=leader, valid=val, loss=loss, auc=.98 - loss / 3,
                    brier=.49 * loss, rounds=33 * leader + k, both=max(one, two) / 10,
                    one=one / 10, two=two / 10,
                ))
            paths[m] = steps
        panel[t] = dict(
            paths=paths, start=max(p[0]["both"] for p in paths.values()),
            cap=max(p[2]["both"] for p in paths.values()),
            title=f"Условная задача {j+1}", n=[135000, 32000, 41700],
        )
    return panel


class OfflineReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = synthetic()

    def test_self_contained_ordered_and_safe(self):
        data = copy.deepcopy(self.panel)
        data["mot"]["title"] = '</script><img src="network"> & №1'
        data["mot"]["paths"]["flat"][0]["other"] = "excluded"
        page = demo.render(data)
        self.assertEqual(page, demo.render(dict(reversed(list(data.items())))))
        text = page.decode()
        self.assertNotIn('<img src=', text)
        self.assertNotIn("excluded", text)
        self.assertNotIn("<script src=", text)
        self.assertNotIn("https:", text)
        payload = json.loads(text.split('id="archive">')[1].split("</script>")[0])
        self.assertEqual(list(payload), list(ledger.TASKS))
        self.assertEqual(payload["mot"]["title"], data["mot"]["title"])
        self.assertEqual(payload["mot"]["paths"]["flat"][7]["winner"], 8)
        self.assertIn(demo.CORE, text)

    def test_invalid_budget_clock_and_leader(self):
        for key, value in (("cap", 999), ("start", 0), ("one", -1), ("both", .1),
                           ("rounds", 0), ("winner", 2), ("auc", float("nan")),
                           ("loss", .01), ("valid", .03)):
            with self.subTest(key=key):
                item = copy.deepcopy(self.panel["mot"])
                if key in ("cap", "start"):
                    item[key] = value
                else:
                    item["paths"]["flat"][1][key] = value
                with self.assertRaises(ValueError):
                    demo.render({**self.panel, "mot": item})

    def test_interface_exclusive_output_and_check(self):
        dest = Mock(open=mock_open())
        expected = demo.render(self.panel)
        dest.read_bytes.return_value = expected
        tables = SimpleNamespace(interactive=lambda: self.panel)
        with patch.object(demo, "OUTPUT", dest), \
                patch.dict(sys.modules, {"research.capped246.tables": tables}), \
                patch("builtins.print"):
            with patch.object(sys, "argv", ["demo.py", "--build"]):
                demo.main()
                dest.open.assert_called_once_with("xb")
                dest.open().write.assert_called_once_with(expected)
                dest.open.side_effect = FileExistsError
                with self.assertRaises(FileExistsError):
                    demo.main()
            with patch.object(sys, "argv", ["demo.py"]):
                demo.main()
                dest.read_bytes.return_value = b"changed"
                with self.assertRaises(ValueError):
                    demo.main()

    @unittest.skipUnless(shutil.which("node"), "Optional JavaScript cross-check requires Node")
    def test_javascript_matches_ledger(self):
        script = demo.CORE + "\nconst panel=" + json.dumps(self.panel, ensure_ascii=True) + r""";
const result=[];
for(const [view,ms] of Object.entries(views)){
 for(const clock of ["both","one","two"]){
  for(const cut of ["matched","1","3","12"]){
   for(const a of overview(panel,view,cut,clock)){
     result.push([view,clock,cut,a.name,a.loss,a.diff,a.cpu,a.used,a.wins,a.ties,
        a.losses,a.finished,a.records.map(e=>e.used)]);
   }
  }
  for(const task of Object.values(panel))for(const full of [false,true]){
   const {start,end,ticks}=limits(task,ms,clock,full);
   for(const m of ms){
    const steps=stairs(task.paths[m],clock,start,end);
    if(steps.some((s,i)=>i && s.at<=steps[i-1].at))throw Error("Duplicate time label");
    for(const t of ticks){
     const e=steps.filter(s=>s.at<=t).at(-1).step;
     if(e!==pick(task.paths[m],t,clock))throw Error("Wrong incumbent");
    }
   }
  }
 }
}
const task=panel.mot;
const {ticks}=limits({...task,start:task.cap},raw,"both",false);
if(ticks.length!==1 || ticks[0]!==task.cap)throw Error("Bad singleton");
const line=task.paths.flat;
if(pick(line,line[7].both).winner!==8)throw Error("Simultaneous improvement ignored");
console.log(JSON.stringify(result));
"""
        proc = subprocess.run(
            [shutil.which("node"), "--v8-pool-size=1", "-"], input=script, encoding="utf-8",
            check=True, capture_output=True, timeout=15,
        )
        result = json.loads(proc.stdout)
        self.assertEqual(len(result), (5 + 6 + 3) * 3 * 4)
        for view, clock, cut, name, loss, diff, cpu, used, w, t, l, exhausted, slots in result:
            def at(item, method):
                path = item["paths"][method]
                if cut == "matched":
                    return ledger.pick(path, item["cap"], clock)
                return path[int(cut)-1]

            base = "flat" if view == "raw" else "relay"
            chosen = [at(item, name) for item in self.panel.values()]
            deltas = [at(item, base)["loss"] - row["loss"]
                      for item, row in zip(self.panel.values(), chosen)]
            self.assertEqual(slots, [row["used"] for row in chosen])
            self.assertEqual(exhausted, slots.count(12))
            self.assertEqual(w, sum(x < -1e-12 for x in deltas))
            self.assertEqual(l, sum(x > 1e-12 for x in deltas))
            self.assertEqual(t, len(deltas) - w - l)
            self.assertAlmostEqual(diff, fsum(deltas) / len(deltas))
            for k, number in (("loss", loss), (clock, cpu), ("used", used)):
                self.assertAlmostEqual(number, fsum(e[k] for e in chosen) / len(chosen))


if __name__ == "__main__":
    unittest.main()
