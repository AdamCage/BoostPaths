"""Verify the weighted native prefixes and complementary weight hashes without model packages."""
from math import isfinite

from research.capped246.ledger import LIBS, require
from research.energy255.ledger import validate as validate_paths


def _digest(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def validate(key, fit, grid, info):
    """Check one library record against the 263 configuration list and role sizes."""
    traces = fit["traces"]
    require(key[0] in ("circor", "musk") and key[2] in LIBS and _digest(fit["fold"])
            and len(traces) == 2, "Native assignment")
    require(sum(s["groups"] for s in traces) <= info["groups"][1], "Native groups")
    for i, trace in enumerate(traces):
        require(1 <= trace["groups"] <= trace["calibrate"] == traces[1-i]["stop"]
                and trace["calibrate"] + trace["stop"] == info["n"][1]
                and _digest(trace["digest"]), "Native validation roles")
        hashes = trace["weight_hashes"]
        other = traces[1-i]["weight_hashes"]
        require(set(hashes) == {"train", "stop", "calibrate"} and all(map(_digest, hashes.values()))
                and hashes["train"] == other["train"] and hashes["stop"] == other["calibrate"],
                "Native unit weights")
        require(isfinite(trace["mu"]) and isfinite(trace["b"]) and 0 <= trace["w"] < float("inf")
                and 1.-1.e-10 <= trace["effective"] <= trace["groups"]+1.e-10
                and 0 <= trace["steps"] <= 800 and 0 <= trace["gap"] < float("inf")
                and 0 <= trace["value"] <= trace["start"]+1.e-7 < float("inf"),
                "Native scale calibration")
        validate_paths(dict(key=key, paths=trace["paths"], clocks=[]), grid)
