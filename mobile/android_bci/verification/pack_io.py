"""Shared integrity and validation-only checks for the Android verification tools."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def content_hash(data):
    """Canonical digest of a synthetic corpus or fixture index."""
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def check_hash(value, what="SHA-256"):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"Invalid {what}")
    return value


def validation(record, expected=None):
    if not isinstance(record, dict) or record.get("split") != "val":
        raise ValueError("Only split=val is permitted")
    digest = check_hash(record.get("val_index_sha256"), "val_index_sha256")
    if expected is not None and digest != expected:
        raise ValueError("Validation index mismatch")
    return digest


def read_json(path):
    def invalid(value):
        raise ValueError(f"Nonfinite JSON value {value} in {path}")

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError(f"Duplicate JSON key in {path}")
        return obj

    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique, parse_constant=invalid)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def member(root, name):
    """Disallow escaping the selected validation directory, including via symlinks."""
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or Path(name).is_absolute():
        raise ValueError(f"Invalid bundle path {name!r}")
    return path


def verify_file(path, digest, size=None):
    if (size is not None and path.stat().st_size != size) or sha256(path) != check_hash(digest):
        raise ValueError(f"Size or SHA-256 mismatch in {path.name}")


@contextmanager
def new_directory(destination):
    """Publish the complete directory only after all checks pass."""
    destination = Path(destination)
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError(f"Output directory is occupied: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "output"
        root.mkdir()
        yield root
        os.replace(root, destination)
