"""Author native template fixtures. Call fixed_base() and furnished() from a family constructor."""

import json
from pathlib import Path

from .behavior_assets import asset_root
from .templates import declarations, fixed_source, template_id


def fixed_base(template, source_alias, new_alias, benchmark=None):
    from common.io import benchmark_root

    root = Path(benchmark) if benchmark is not None else benchmark_root()
    row = next(row for row in json.loads((root / "catalogue.json").read_text())["tasks"]
               if row["alias"] == source_alias)
    spec = declarations()[template_id(template)]
    variant = spec.get("variant", row["variant"])
    task, scene = fixed_source(root, row, variant)
    old_source = scene["source"]["json"]
    source = json.loads((root / "sources/json_clean" / old_source).read_text())
    new_source = str(Path(old_source).with_name(new_alias + ".json"))
    # Some fixed mechanisms also bind the source path inside their active patches.
    def replace_path(value):
        if isinstance(value, dict):
            return {key: replace_path(item) for key, item in value.items()}
        if isinstance(value, list):
            return [replace_path(item) for item in value]
        return new_source if value == old_source else value

    task, scene = replace_path(task), replace_path(scene)
    task["scene_file"] = f"scenes/{new_alias}.yaml"
    row.update(alias=new_alias, parent_alias=source_alias, variant=variant,
               task_file=f"tasks/{new_alias}.yaml", scene_file=task["scene_file"],
               release_support_edges=spec.get("release_support_edges", True))
    return {"template": spec["id"], "row": row, "task": task, "scene": scene, "source": source}


def furnished(scene_model):
    """Return the installed furniture and objects with their native room and pose."""
    data = json.loads((asset_root() / "scenes" / scene_model / "json" / f"{scene_model}_best.json").read_text())
    registry = data["state"]["registry"]["object_registry"]
    items = {}
    for name, record in data["objects_info"]["init_info"].items():
        pose = registry.get(name, {}).get("root_link")
        if pose is not None:
            items[name] = {**record["args"], "position": pose["pos"], "orientation": pose["ori"]}
    return items
