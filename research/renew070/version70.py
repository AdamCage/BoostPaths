"""Recreate the measured signature before the odds zero-radius safeguard."""

import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INITIAL = "c0cb83958e258b9aa3d8e557a2267d086c7c9f5dabe3a59f965e10189659935f"
BEFORE = "    score = delta @ (y - expit(base))"
AFTER = "    score = delta @ (y - expit(base))\n    if radius == 0.0:\n        return Vote(0.0, 0.0, 0.0)"


def measured():
    files = [
        HERE / name
        for name in (
            "budget70.py",
            "pilot_plan.md",
            "pilot70.py",
            "pilot_selection.csv",
            "transfer_plan.md",
            "laws_plan.md",
            "laws70.py",
            "units_plan.md",
            "units_groups.csv",
            "units_domains.csv",
        )
    ]
    files += [
        ROOT / "src" / "boostpaths" / name
        for name in ("pursuit_base.py", "pursuit_search.py", "pursuitpair.py")
    ]
    files.append(ROOT / "results/069/manifest.json")
    original = []
    for p in files:
        body = p.read_text(encoding="utf-8")
        if p.name == "pursuit_search.py":
            assert body.count(BEFORE) == 1
            body = body.replace(AFTER, BEFORE)
        original.append(body.encode())
    value = hashlib.sha256(b"".join(original)).hexdigest()
    assert value == INITIAL
    return value


if __name__ == "__main__":
    print(measured())
