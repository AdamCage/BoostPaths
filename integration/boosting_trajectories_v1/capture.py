"""The only filesystem-facing hook. Read the two designated files only."""
from hashlib import sha256
from pathlib import Path

from episteme.domains import api

from .metrics import PACK_ID, parse


def read(source):
    root = Path(source).absolute()
    files = {}
    for name in ("scores.csv", "manifest.json"):
        path = root / name
        if not path.is_file() or path.is_symlink() or path.resolve().parent != root.resolve():
            raise ValueError(f"expected regular file {name}")
        with path.open("rb") as stream:
            data = stream.read(api.MAX_BLOB_BYTES + 1)
        if not data or len(data) > api.MAX_BLOB_BYTES:
            raise ValueError(f"empty or oversized file {name}")
        files[name] = data
    groups, protocol = parse(files)
    digest = sha256(files["scores.csv"]).hexdigest()
    return api.CaptureBundle(
        pack_id=PACK_ID, pack_version="1", source_label="scores-" + digest[:12], files=files,
        audit=dict(groups=len(groups), rows=sum(map(len, groups.values())),
                   protocol_sha256=protocol, scores_sha256=digest, post_hoc=True))
