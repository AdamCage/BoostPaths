from math import comb
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest


REPORT = Path("results/157/Branches.html")


def script():
    return REPORT.read_text(encoding="utf-8").split("<script>")[1].split("</script>")[0]


def test_finite_game_direct_enumeration():
    data = json.loads(script().split("const data=")[1].split(";")[0])
    scores = np.asarray(data["raw"])
    np.testing.assert_allclose(1/(1+np.exp(-scores)), data["grid"])
    for ref, table in enumerate(data["fields"]):
        samples = np.arange(32)
        mixed = np.bitwise_or(np.bitwise_and(samples, samples[:, None]),
                              np.bitwise_and(ref, ~samples[:, None]))
        f = scores[mixed]
        for j in range(5):
            phi = sum((f[k | 1 << j]-f[k])/(5*comb(4, k.bit_count())) for k in range(32) if not k & (1 << j))
            np.testing.assert_allclose(phi, np.asarray(table)[:, j], rtol=0, atol=1e-12)


@pytest.mark.skipif(shutil.which("node") is None, reason="Needs Node.js")
def test_object_and_reference_switches():
    test = """
const assert=require('node:assert/strict');
const state={};
const document={getElementById(i){return state[i]??={querySelectorAll(){return []}}}};
""" + script() + """
assert.equal(focus,31);
assert.equal(ref,0);
const before=state.scores.innerHTML;
change(1,0);
assert.equal(ref,1);
assert.equal(state.scores.innerHTML,before);
change(0,0);
assert.equal(focus,30);
assert.notEqual(state.scores.innerHTML,before);
for(let i=0;i<32;i++){
  choose(i);
  assert(!state.scores.innerHTML.includes('NaN'));
  assert.equal((state.heat.innerHTML.match(/<button/g)||[]).length,32);
  state.copy.onclick();
  assert.equal(focus,ref);
  assert.equal((state.bars.innerHTML.match(/width:0%/g)||[]).length,5);
}
state.reset.onclick();
assert.equal(state.scores.innerHTML,before);
"""
    subprocess.run(["node", "-"], input=test, encoding="utf-8", check=True, capture_output=True)
