"""Prepare scene-first releases with worldleague template-prepare."""

from collections import defaultdict
from functools import lru_cache
from importlib import import_module
import json
import os
from pathlib import Path

import numpy as np

from common.io import write_json
from . import data_root
from .benchmark_choices import axes, fixed_alternatives, group_key
from .templates import declarations, read_data, template_id, write_reference


MODULES = {"D1": "navigation", "D2": "navigation", "D3": "dynamics",
           "D4": "dynamics", "D5": "memory", "D6": "memory"}


def author(dimension):
    return import_module(f".{MODULES[dimension]}", __package__)


@lru_cache(maxsize=2)
def inventories(directory):
    directory = Path(directory)

    def inventory_file(name):
        path = directory / (name + ".json")
        return path if path.is_file() else directory / (name + ".json.gz")

    rooms = read_data(inventory_file("rooms-and-sites"))["scenes"]
    models = defaultdict(list)
    geometry_path = inventory_file("dynamics-geometry")
    geometry = read_data(geometry_path)["models"] if geometry_path.is_file() else {}
    for model in read_data(inventory_file("pickup-candidates"))["models"]:
        model.update(geometry.get(f'{model["category"]}/{model["model"]}', {}))
        models[model["category"]].append(model)
    return rooms, dict(models)


def prepared_choices(template, inventory, benchmark, fixtures):
    """Exclude four simultaneous matches to a single fixed alternative before sampling."""
    original = declarations()[template_id(template)]
    spec = {k: v for k, v in original.items() if k not in ("sources", "alternative_anchors", "previous_id")}
    module = author(spec["dimension"])
    scenes, models = inventories(Path(inventory).resolve())
    geometry_path = Path(inventory) / "benchmark_geometry.json"
    if not geometry_path.is_file():
        geometry_path = data_root() / "inventory" / "benchmark_geometry.json"
    alternatives = fixed_alternatives(benchmark, fixtures, geometry_path)
    fixed = {group_key(item["axes"]) for item in alternatives}
    choices = []
    for scene_name, scene in scenes.items():
        if spec["recipe"] == "ordered_room_pickup":
            bindings = module.ordered_choices(spec, scene_name, scene["rooms"], models, alternatives)
        else:
            bindings = module.choices(spec, scene_name, scene["rooms"], models)
        choices.extend({**binding, "scene": scene_name} for binding in bindings
                       if group_key(axes(binding["workspace"], binding["branch"])) not in fixed)
    return spec, choices


def development_fixture(spec, choice, inventory, fixtures, seed=0, alias=None):
    """Write a named authoring fixture from a retained choice, before production."""
    scenes, models = inventories(Path(inventory).resolve())
    scene_name = choice["scene"]
    module = author(spec["dimension"])
    name = choice.get("calibration", choice["branch"])
    alias = alias or f'dev-{spec["id"]}-{name.replace("/", "-").replace(" ", "-")}-{scene_name}'
    base, _, failure = module.build(spec, scene_name, scenes[scene_name]["rooms"], choice, models,
                                    np.random.default_rng(seed), alias)
    if failure is not None:
        raise ValueError(f"Development placement: {failure}")
    # Rebuilding a named definition invalidates its previous native observation.
    (fixtures / alias / "calibration.json").unlink(missing_ok=True)
    write_reference(spec["id"], base, fixtures)
    write_json(fixtures / alias / "choice.json", {"template": spec["id"], "dimension": spec["dimension"],
               "calibration": name, "choice": choice, "seed": seed})
    return alias


def observe_fixture(session, task, folder):
    """Measure the template mechanism in its named native development fixture."""
    request = json.loads((folder / "choice.json").read_text())
    request["template"] = template_id(request["template"])
    reading = author(request["dimension"]).probe(session, task, request["choice"])
    result = {**request, "alias": task.alias, **reading}
    write_json(folder / "calibration.json", result)
    return result


def prepare(template, inventory, benchmark, fixtures, output, prepared=None):
    spec, choices = prepared or prepared_choices(template, inventory, benchmark, fixtures)
    supported = set()
    for path in sorted(fixtures.glob("*/choice.json")):
        request = json.loads(path.read_text())
        measurement = path.with_name("calibration.json")
        if template_id(request["template"]) == spec["id"] and measurement.is_file():
            data = json.loads(measurement.read_text())
            if data["supported"]:
                supported.add(data["calibration"])
    released = [c for c in choices if c.get("calibration", c["branch"]) in supported]
    release = {"template": spec, "inventory": os.path.relpath(Path(inventory).resolve(), output.parent.resolve()),
               "branches": released}
    if spec["recipe"] == "category_collection":
        # Many routes share exactly the same set of supported pickup categories.
        pools = {}
        rows = []
        for choice in released:
            row = choice.copy()
            categories = tuple(row.pop("categories"))
            row["category_pool"] = pools.setdefault(categories, len(pools))
            rows.append(row)
        release.update(branches=rows, category_pools=list(pools))
    write_json(output, release)
    return release


class SceneSampler:
    """Visit new layouts first, spreading draws over their supported branches."""
    def __init__(self, release, directory, seed):
        spec = release["template"]
        self.spec = {**spec, "id": template_id(spec["id"])}
        self.module = author(self.spec["dimension"])
        self.scenes, self.models = inventories((directory / release["inventory"]).resolve())
        self.groups = defaultdict(lambda: defaultdict(list))
        for choice in release["branches"]:
            if "category_pool" in choice:
                choice = {**choice, "categories": release["category_pools"][choice["category_pool"]]}
            self.groups[choice["scene"]][choice["branch"]].append(choice)
        available = {choice["branch"] for choice in release["branches"]}
        self.release_missing = {branch: "No eligible calibrated choices." for branch in
                                self.module.BRANCHES[self.spec["id"]] if branch not in available}
        rng = np.random.default_rng(seed)
        layout_order = list(self.groups)
        rng.shuffle(layout_order)
        branch_order = {scene: list(self.groups[scene]) for scene in layout_order}
        for branches in branch_order.values():
            rng.shuffle(branches)
        # Breadth first by scene. One pass covers every (scene, mechanism) before repeated draws.
        self.schedule = [(scene, branches[index]) for index in range(max(map(len, branch_order.values()), default=0))
                         for scene, branches in branch_order.items() if index < len(branches)]
        self.missing = set(self.schedule)
        self.cursor = 0

    def draw(self, rng, alias):
        if self.cursor == len(self.schedule):
            self.schedule.sort(key=lambda pair: pair not in self.missing)
            self.cursor = 0
        scene, branch = self.schedule[self.cursor]
        self.cursor += 1
        options = self.groups[scene][branch]
        choice = options[int(rng.integers(len(options)))]
        base, parameters, failure = self.module.build(self.spec, scene, self.scenes[scene]["rooms"],
                                                     choice, self.models, rng, alias)
        if failure is None:
            self.missing.discard((scene, branch))
        return base, choice, parameters, failure
