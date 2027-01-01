"""Versioned binary archive for a known set of model types, without arbitrary imports."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import tempfile
import zlib

import numpy as np


_MAGIC = b"BoostPaths\x00"
_VERSION = 1
_HEADER = struct.Struct("<HQQ32s")


def _name(t):
    return t.__module__+"."+t.__qualname__


def dump(path, model, allowed):
    chunks = bytearray()

    def pack(a):
        if isinstance(a, np.generic):
            return pack(a.item())
        if a is None or type(a) in (str, bool, int):
            return a
        if type(a) is float:
            return a if np.isfinite(a) else ["float", str(a)]
        if isinstance(a, np.ndarray):
            if a.dtype.hasobject or a.dtype.fields is not None:
                raise TypeError("Store plain numeric or Unicode arrays only")
            start = len(chunks)
            chunks.extend(a.tobytes(order="C"))
            return ["array", a.dtype.str, a.shape, start, len(chunks)]
        if type(a) in (tuple, list):
            return [type(a).__name__, [pack(v) for v in a]]
        if type(a) is dict:
            return ["dict", [[pack(k), pack(v)] for k, v in a.items()]]
        if type(a) not in allowed:
            raise TypeError(f"Unregistered model component {_name(type(a))}")
        if isinstance(a, tuple):
            return ["record", _name(type(a)), pack(tuple(a))]
        return ["object", _name(type(a)), pack(vars(a))]

    meta = json.dumps(pack(model), ensure_ascii=False, allow_nan=False, separators=(",",":")).encode()
    stream = zlib.compress(meta + chunks, level=5)
    header = _HEADER.pack(_VERSION, len(meta), len(chunks), hashlib.sha256(stream).digest())
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(_MAGIC + header)
            f.write(stream)
        except Exception:
            f.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load(path, allowed):
    types = {_name(cls):cls for cls in allowed}
    with Path(path).open("rb") as f:
        if f.read(len(_MAGIC)) != _MAGIC:
            raise ValueError("Invalid BoostPaths archive")
        header=f.read(_HEADER.size)
        if len(header)!=_HEADER.size:
            raise ValueError("Truncated model header")
        version, size, n, checksum = _HEADER.unpack(header)
        if version != _VERSION:
            raise ValueError(f"Unsupported BoostPaths model format version {version}")
        stream = f.read()
    if hashlib.sha256(stream).digest() != checksum:
        raise ValueError("Model payload checksum mismatch")
    if n+size > 2**32:
        raise ValueError("Model too large for format 1")
    dec = zlib.decompressobj()
    raw = dec.decompress(stream, n+size+1)
    if len(raw) != n+size or not dec.eof or dec.unused_data:
        raise ValueError("Invalid model size")
    values = memoryview(raw)[size:]

    def unpack(a):
        if type(a) is not list:
            if a is not None and type(a) not in (str, bool, float, int):
                raise ValueError("Malformed scalar")
            return a
        kind = a[0]
        if kind == "array":
            _, dtype, shape, i, j = a
            dt = np.dtype(dtype)
            if dt.hasobject or dt.fields is not None or not 0 <= i <= j <= n:
                raise ValueError("Invalid model array")
            return np.frombuffer(values[i:j], dtype=dt).reshape(shape).copy()
        if kind == "float":
            return float(a[1])
        if kind == "dict":
            return {unpack(k):unpack(v) for k,v in a[1]}
        if kind == "list":
            return [unpack(v) for v in a[1]]
        if kind == "tuple":
            return tuple(unpack(v) for v in a[1])
        if kind in ("record","object") and a[1] in types:
            cls = types[a[1]]
            state = unpack(a[2])
            if kind == "record" and issubclass(cls,tuple):
                return cls(*state)
            if not isinstance(state,dict) or any(
                    not isinstance(k,str) or k.startswith("__") for k in state):
                raise ValueError("Invalid component state")
            obj = object.__new__(cls)
            obj.__dict__.update(state)
            return obj
        raise ValueError("Unknown model component")

    return unpack(json.loads(raw[:size]))
