"""Read a frozen score sheet, its manifest and its lock when declared."""
import json
from pathlib import Path

from episteme.domains import api

from .ranking import GROUPS, N, PACK, digest, rankings, validate_manifest


def capture(source):
    root = Path(source).resolve()

    def read(name):
        path = root / name
        if not path.is_file() or path.is_symlink() or path.resolve().parent != root:
            raise ValueError(f"expected regular file {name}")
        with path.open("rb") as stream:
            data = stream.read(api.MAX_BLOB_BYTES + 1)
        if not 0 < len(data) <= api.MAX_BLOB_BYTES:
            raise ValueError(f"invalid input size for {name}")
        return data

    files = {f: read(f) for f in ("manifest.json", "scores.csv")}
    if "protocol_lock_sha256" in json.loads(files["manifest.json"]):
        files["protocol.lock.json"] = read("protocol.lock.json")
    protocol = validate_manifest(files)
    ranks = rankings(files["scores.csv"])
    scores = digest(files["scores.csv"])
    return api.CaptureBundle(
        pack_id=PACK, pack_version="1", source_label="transfer-" + scores[:12], files=files,
        audit=dict(cohorts=len(ranks), rows=N * len(GROUPS), protocol_sha256=protocol,
                   scores_sha256=scores, post_hoc=True))
