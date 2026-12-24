"""Capture and verify the input tables and their protocol snapshot."""
from pathlib import Path

from episteme.domains import api

from .design import GROUPS, INPUTS, PACK, TRIALS, digest, paired_rows, validate_manifest


def capture(source):
    root = Path(source).resolve()
    files = {}
    for name in INPUTS:
        path = root / name
        if not path.is_file() or path.is_symlink() or path.resolve().parent != root:
            raise ValueError(f"expected regular file {name}")
        with path.open("rb") as stream:
            data = stream.read(api.MAX_BLOB_BYTES + 1)
        if not 0 < len(data) <= api.MAX_BLOB_BYTES:
            raise ValueError(f"invalid input size for {name}")
        files[name] = data
    protocol = validate_manifest(files)
    pairs = paired_rows(files)
    return api.CaptureBundle(
        pack_id=PACK, pack_version="1", source_label="credit-011-" + digest(files["metrics.csv"])[:12],
        files=files, audit=dict(pairs=len(pairs), metrics_rows=len(GROUPS), post_hoc=True,
                                tuning_rows=len(GROUPS) * len(TRIALS), protocol_sha256=protocol))
