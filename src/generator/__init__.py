"""Offline WorldLeague training generator. Run worldleague generate --help."""

import os
from pathlib import Path


def data_root():
    """Locate the downloaded generator data for template lookup and preparation."""
    return Path(os.environ.get("WORLDLEAGUE_GENERATOR_DATA", "outputs/generator-data")).expanduser()
