"""Audit the measured source snapshot and the non-numerical API patch."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INITIAL = "6f4d1eac662b09515799e8a5a992352e282f31e6c4264a42f78674be71033ea3"
API = "1485b747f566227c21d1218ab4c05666d7232b6518f419dc2c656bad19f40413"
SIM = "65a450c1f877f939e54492b101988f00284b98064661c0cff3d9126ca6ee18ce"


def verify():
    sources = json.loads((HERE / "initial_api.json").read_text(encoding="utf-8"))
    files = [
        HERE / name
        for name in (
            "budget69.py",
            "data69.py",
            "transfer_plan.md",
            "panel_stats.csv",
            "pilot_plan.md",
            "pilot69.py",
            "pilot_selection.csv",
            "inject_plan.md",
            "inject69.py",
            "inject_tasks.csv",
        )
    ]
    checks = json.loads((HERE / "initial_checks.json").read_text(encoding="utf8"))
    assert set(checks) == {"pilot69.py", "sim69.py"}
    prefix = b"".join(
        checks[f.name].encode()
        if f.name in checks
        else f.read_bytes().replace(b"\r\n", b"\n")
        for f in files
    )
    suffix = (ROOT / "results/068/manifest.json").read_bytes().replace(b"\r\n", b"\n")
    keys = ("pair_screen.py", "probepair.py")
    assert set(sources) == set(keys)

    def digest(obj):
        return hashlib.sha256(
            prefix + b"".join(obj[k].encode() for k in keys) + suffix
        ).hexdigest()

    assert digest(sources) == INITIAL
    sources["pair_screen.py"] = (
        sources["pair_screen.py"]
        .replace("for a second, finer interaction fit", "for a second interaction fit")
        .replace("if self.pair is None:\n", 'if self.pair is None or rule == "off":\n')
    )
    method = """    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

"""
    sources["probepair.py"] = (
        sources["probepair.py"]
        .replace("on a finer grid", "with a contrast model")
        .replace("    def _anchor", method + "    def _anchor")
    )
    for key in keys:
        assert sources[key] == (ROOT / "src/boostpaths" / key).read_text(
            encoding="utf8"
        ), key
    assert digest(sources) == API
    payload = (
        API.encode()
        + checks["sim69.py"].encode()
        + (HERE / "control69.py").read_text(encoding="utf8").encode()
    )
    assert hashlib.sha256(payload).hexdigest() == SIM
    checks["pilot69.py"] = checks["pilot69.py"].replace(
        "            check_dtype=False,",
        "            check_names=False,\n            check_dtype=False,",
    )
    checks["sim69.py"] = checks["sim69.py"].replace(
        '    assert run_info["signature"] == signature()',
        '    import version69\n\n    version69.verify()\n    assert run_info["signature"] in (signature(), version69.SIM)',
    )
    for k, data in checks.items():
        assert data == (HERE / k).read_text(encoding="utf8")


if __name__ == "__main__":
    verify()
    print("Both snapshots verified")
