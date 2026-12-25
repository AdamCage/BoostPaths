"""Offline provenance and development-set screening for stage 054.

An unmatched query still needs a manual provenance check. This module never
downloads candidate tables and does not import an estimator or a data loader.
"""
import argparse
from collections import Counter
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from urllib.parse import unquote
import unicodedata


ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "research" / "development-registry.csv"
FIELDS = (
    "source_id", "family_id", "kind", "task", "title", "positive_target", "unit",
    "dependence", "variant", "stages", "review", "reference", "attribution", "license",
    "dossier", "code", "code_sha256", "n_prepared", "raw_files", "raw_sha256",
    "panel_sha256", "blocked_aliases", "status",
)
KINDS = {"uci-observed", "uci-constructed", "credit-panel", "simulation", "fixture"}


def parts(value):
    return value.split("|") if value else []


def read(path=REGISTRY):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Unexpected registry header")
        return list(reader)


def _key(value):
    s = unicodedata.normalize("NFKC", unquote(str(value))).casefold().strip().rstrip("/")
    s = re.sub(r"^(?:(?:https?://)?(?:dx\.)?doi\.org/|doi:\s*)", "", s)
    uci = re.fullmatch(r"(?:uci[-_: ]*|(?:https?://)?(?:www\.)?archive\.ics\.uci\.edu/"
                       r"(?:dataset|static/public)/)(\d+)(?:[/?#].*)?", s)
    if uci:
        return f"uci-{int(uci[1])}"
    return re.sub(r"[\s_+-]+", "-", s)


def blocked_families(rows, *identifiers):
    """Match explicit identifiers, DOI links, aliases, names and fingerprints.

    Pass UCI IDs as 'uci-17' or their UCI URLs. A prepared panel fingerprint
    can return more than one family. Bare integers are not global identifiers.
    """
    query = {_key(v) for v in identifiers} - {""}
    families = set()
    for r in rows:
        names = [r[k] for k in ("source_id", "family_id", "task", "title",
                                "reference", "panel_sha256")]
        names += parts(r["blocked_aliases"]) + parts(r["raw_sha256"])
        if any(_key(x) in query for x in names):
            families.add(r["family_id"])
    return sorted(families)


def _path(name, root):
    location = (root / name).resolve()
    if not location.is_relative_to(root.resolve()) or Path(name).is_absolute():
        raise ValueError(f"Expected repository-relative input: {name}")
    return location


def check(rows, *, root=ROOT, raw=False):
    """Check structure, protocol coverage and code hashes. Raw verification is opt-in."""
    stages, names, local = set(), set(), set()
    optional = {"n_prepared", "raw_files", "raw_sha256", "panel_sha256", "blocked_aliases", "stages"}
    for r in rows:
        source = r["source_id"]
        if (set(r) != set(FIELDS) or any(v is None or v != v.strip() for v in r.values())
                or any(not r[k] for k in set(FIELDS) - optional)):
            raise ValueError(f"Missing field in {source}")
        if source in names or r["status"] != "development" or r["kind"] not in KINDS:
            raise ValueError(f"Duplicate or invalid source: {source}")
        names.add(source)
        if not _path(r["dossier"], root).is_file():
            raise ValueError(f"Missing documentation: {source}")
        codes = parts(r["stages"])
        if codes != sorted(set(codes)) or (not codes and not source.startswith("review-")):
            raise ValueError(f"Invalid stages: {source}")
        stages.update(codes)
        external = r["kind"] in {"uci-observed", "uci-constructed", "credit-panel"}
        if (bool(r["raw_files"]) != external or bool(r["n_prepared"]) != external
                or (external and (int(r["n_prepared"]) <= 0 or not r["reference"].startswith("https://")))):
            raise ValueError(f"Invalid external metadata: {source}")
        if any(not re.fullmatch("[0-9a-f]{64}", digest)
               for k in ("code_sha256", "panel_sha256", "raw_sha256") for digest in parts(r[k])):
            raise ValueError(f"Invalid hash: {source}")
        for path, digest in zip(parts(r["code"]), parts(r["code_sha256"]), strict=True):
            data = _path(path, root).read_bytes().replace(b"\r\n", b"\n")
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"Code differs from snapshot: {path}")
        for name, digest in zip(parts(r["raw_files"]), parts(r["raw_sha256"]), strict=True):
            path = _path(name, root)
            local.add(name)
            if raw:
                with path.open("rb") as stream:
                    if file_digest(stream, "sha256").hexdigest() != digest:
                        raise ValueError(f"Raw checksum failure: {name}")
    if stages != {f"{i:03d}" for i in range(1, 54)}:
        raise ValueError("Expected complete stage coverage 001–053")
    for code in stages:
        if not (root / "research" / "protocols" / f"{code}.md").is_file():
            raise ValueError(f"Missing protocol {code}")
    return dict(records=len(rows), families=len({r["family_id"] for r in rows}),
                kinds=dict(Counter(r["kind"] for r in rows)), stages=len(stages),
                raw_inputs=len(local), raw_checked=len(local) if raw else 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-raw", action="store_true", help="Require every local raw snapshot")
    parser.add_argument("--match", nargs="+", help="Screen metadata, never declare eligibility")
    args = parser.parse_args()
    records = read()
    result = check(records, raw=args.check_raw)
    if args.match:
        result["matches"] = {v: blocked_families(records, v) for v in args.match}
        result["unmatched"] = "manual provenance review required"
    print(json.dumps(result, sort_keys=True))
