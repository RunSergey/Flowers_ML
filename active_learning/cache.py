"""Versioned embedding cache; a backbone change invalidates all prior vectors."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class EmbeddingCache:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.marker = self.directory / "backbone.json"

    def activate(self, backbone_sha256):
        previous = json.loads(self.marker.read_text())["sha256"] if self.marker.exists() else None
        if previous != backbone_sha256:
            for path in self.directory.glob("*.npy"):
                path.unlink()
            self.marker.write_text(json.dumps({"sha256": backbone_sha256}))
        return previous != backbone_sha256

    def _path(self, sample_id):
        return self.directory / (hashlib.sha256(sample_id.encode()).hexdigest() + ".npy")

    def get(self, sample_id):
        path = self._path(sample_id)
        return np.load(path) if path.exists() else None

    def put(self, sample_id, vector):
        path = self._path(sample_id)
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as stream:
            np.save(stream, np.asarray(vector, dtype=np.float32))
        temp.replace(path)
