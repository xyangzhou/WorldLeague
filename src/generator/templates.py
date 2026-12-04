"""Prepare template domains from development fixtures. Run worldleague template-prepare --help."""

import gzip
import json
from functools import lru_cache
from pathlib import Path

import yaml

from common.io import write_json
from . import data_root


PACKAGE = Path(__file__).parent
YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def read_yaml(path):
    return yaml.load(path.read_text(), Loader=YAML_LOADER)


def declarations():
    return {spec["id"]: spec for path in sorted((PACKAGE / "templates").glob("*.yaml"))
            for spec in read_yaml(path)}


@lru_cache(maxsize=1)
def _previous_ids():
    return {spec["previous_id"]: name for name, spec in declarations().items() if "previous_id" in spec}


def template_id(name):
    """Resolve the template ID stored in a prepared release or development fixture."""
    return _previous_ids().get(name, name)


def fixed_source(root, row, variant):
    task = read_yaml(root / row["task_file"])
    scene = read_yaml(root / task["scene_file"])
    scene["scene"]["variants"] = {variant: scene["scene"]["variants"][variant]}
    return task, scene


def layout_reference(benchmark, fixtures, layout, pickups=None, assets=None):
    """Author a named collection fixture from the installed furnished layout and pickup assets."""
    from .collection_layout import author

    spec = declarations()["d1-ordered-room-pickup"]
    base = author(spec, benchmark, layout, pickups, assets)
    return write_reference(spec["id"], base, fixtures)


def write_reference(template, base, fixtures):
    """Save a fixed development definition using the regular task, scene and ESI file formats."""
    row, task, scene = (base[key] for key in ("row", "task", "scene"))
    root = fixtures / row["alias"] / "definition"
    # A new definition needs its own native measurement before it can enter a release.
    (root.parent / "observations.json").unlink(missing_ok=True)
    (root.parent / "interaction.json").unlink(missing_ok=True)
    for rel, document in ((row["task_file"], task), (task["scene_file"], scene)):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(document, sort_keys=False))
    write_json(root / "sources/json_clean" / scene["source"]["json"], base["source"])
    write_json(root / "catalogue.json", {"generator_template": template_id(template), "tasks": [row]})
    return row["alias"]


def read_data(path):
    """Read a JSON document or its gzip-compressed equivalent."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text())


def release_path(template):
    path = Path(template)
    if path.is_file():
        return path
    if path.parent == Path(".") and not path.suffix:
        name = template_id(path.name)
        previous = declarations().get(name, {}).get("previous_id")
        stems = (name, previous) if previous else (name,)
        for stem in stems:
            for suffix in (".json.gz", ".json"):
                candidate = data_root() / "released" / (stem + suffix)
                if candidate.is_file():
                    return candidate
    raise FileNotFoundError(
        f"Cannot find template {template!s}. Pass a prepared JSON file or set "
        "WORLDLEAGUE_GENERATOR_DATA to the directory containing released/ and inventory/."
    )
