"""Benchmark and generator JSON files.

Used by worldleague generate --help.
"""
import json
import os
from pathlib import Path
import uuid


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def write_json(path, value):
    """Publish a complete document; writers never share temporary filenames."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x") as handle:
            handle.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def benchmark_root():
    """Locate the benchmark selected for this process."""
    root = Path(__file__).resolve().parents[2]
    return Path(os.environ.get("WORLDLEAGUE_BENCHMARK", root / "benchmark")).resolve()


def read_catalogue(root):
    return json.loads((Path(root) / "catalogue.json").read_text())["tasks"]
