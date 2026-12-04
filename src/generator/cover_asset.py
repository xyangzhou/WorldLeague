"""Author an uncover-object development fixture with an installed BEHAVIOR asset.

Call author(spec, benchmark, "bar_soap") with the d2-uncover-hidden-objects declaration.
"""

import json
from pathlib import Path, PurePosixPath

from common.io import read_catalogue

from .behavior_assets import asset_models, asset_root, furnished_starts
from .collection import replace_objective
from .native_workspace import fixed_base, furnished
from .templates import fixed_source


_REDRAPE = "worldleague.adapters.deformable_redrape"


def _bind_cover(cover, source_path, item):
    cover["source_identity"] = source_path
    cover["bindings"]["item"] = dict(item)


def _esi_source(source, alias, question, answer, redrape):
    previous = json.loads(source["metadata_json"])
    item = redrape["item_asset"]
    towel = redrape["cloth_asset"]
    metadata = {
        "task_type": previous["task_type"],
        "question_id": alias,
        "resolved_room": source["room"],
        # The legacy ESI postprocessor names its cover actors with this seed.
        "seed": previous["seed"],
        "floor_name": previous["floor_name"],
        "small_item": {
            "category": item["category"],
            "model": item["model"],
            "placement_xy": redrape["source_item_xy"],
        },
        "cloth": {
            "category": towel["category"],
            "model": towel["model"],
            "mass_kg": redrape["cloth_mass_kg"],
            "scale_multiplier": redrape["cloth_scale_multiplier"],
            "drop_clearance_above_item_m": redrape.get("cloth_drop_clearance_m", 0.035),
            "initial_downward_speed_mps": 0.0,
        },
        "camera_poses": {"fov_deg": previous["camera_poses"]["fov_deg"]},
        "render": {"main_view": {"camera_pose": previous["render"]["main_view"]["camera_pose"]}},
        "qa": {"question": question, "answer_text": answer, "options": []},
    }
    return {
        **source, "id": alias, "question": question, "answer": answer, "answer_type": "text",
        "options_json": "[]", "image_paths_json": "[]", "gt_camera_poses": [],
        "metadata_json": json.dumps(metadata),
    }


def author(spec, benchmark, category, model=None, assets=None):
    """Bind a replacement concealed item to T49's native cloth mechanism."""
    root = asset_root() if assets is None else Path(assets)
    installed = asset_models(root, category)
    if model is None:
        model = next(iter(installed), None)
    if model not in installed:
        raise ValueError(f"No installed BEHAVIOR asset for {category}/{model or '*'}")

    benchmark = Path(benchmark)
    parent = next(row for row in read_catalogue(benchmark) if row["alias"] == "T49")
    variant = spec.get("variant", parent["variant"])
    task, scene = fixed_source(benchmark, parent, variant)
    alias = f"behavior-D2-cover-{category}-{model}"
    original_path = PurePosixPath(scene["source"]["json"])
    source_path = original_path.with_name(f"{alias}.json").as_posix()
    source = json.loads((benchmark / "sources/json_clean" / original_path).read_text())
    # The task ID is public. Its existing opaque value hides the category.
    row = {
        **parent, "alias": alias, "variant": variant,
        "task_file": f"tasks/{alias}.yaml", "scene_file": f"scenes/{alias}.yaml",
    }
    task["scene_file"] = row["scene_file"]
    scene["source"]["json"] = source_path

    private = task["private"]
    item = private["bindings"]["item"]
    item.update(category=category, model=model)
    evaluation = private["evaluation"]["parameters"]
    evaluation["source_identity"] = source_path
    _bind_cover(evaluation["deformable_cover"], source_path, item)
    qa = evaluation["terminal_qa"]["questions"][0]
    answer = category.replace("_", " ")
    qa["reference"] = {"kind": "constant", "value": answer}

    patches = scene["scene"]["variants"][variant]["patches"]
    for patch in patches:
        if patch.get("module") == _REDRAPE:
            patch["parameters"]["item_asset"] = dict(item)
        elif patch["operation"] == "prepare_category_interaction":
            layout = patch["layout_parameters"]
            _bind_cover(layout["deformable_cover"], source_path, item)
            parameters = layout["deformable_source_parameters"]
            parameters["source_identity"] = source_path
            _bind_cover(parameters["deformable_cover"], source_path, item)
    redrape = next(patch["parameters"] for patch in patches if patch.get("module") == _REDRAPE)
    source = _esi_source(source, alias, qa["question"], answer, redrape)
    return {"row": row, "task": task, "scene": scene, "source": source}


def author_pair(benchmark, alias, scene_model, room, floor, categories):
    """Place two installed objects under the native towel in a furnished room."""
    base = fixed_base("d2-uncover-hidden-objects", "T50", alias, benchmark)
    row, task, scene, source = (base[k] for k in ("row", "task", "scene", "source"))
    row["generator_branch"] = "uncover_select"
    root = asset_root()
    native_floor = furnished(scene_model)[floor]
    if room not in native_floor["in_rooms"]:
        raise ValueError(f"The intended covered site is outside {room}")
    start = furnished_starts(root, scene_model, [room])[room]["position"]
    source_path = f"Physical Structure/Deformable/{scene_model}/{room}/{alias}.json"
    scene["source"]["json"] = source_path
    private = task["private"]
    bindings = private["bindings"]
    bindings["floor"].update(name=floor, category=native_floor["category"])
    for key, category in zip(("item", "covered_bun"), categories):
        installed = asset_models(root, category)
        if not installed:
            raise ValueError(f"No installed model for {category}")
        bindings[key].update(category=category, model=installed[0])
    item, companion = bindings["item"], bindings["covered_bun"]
    parameters = private["evaluation"]["parameters"]
    before = parameters["source_item_xy"]
    delta = [new - old for new, old in zip(start, before)]

    def translated(position):
        return [position[0] + delta[0], position[1] + delta[1], *position[2:]]

    def bind_parameters(values):
        values.update(source_identity=source_path, source_item_xy=list(start[:2]))
        _bind_cover(values["deformable_cover"], source_path, item)

    bind_parameters(parameters)
    patches = scene["scene"]["variants"][row["variant"]]["patches"]
    for patch in patches:
        if patch.get("module") == _REDRAPE:
            params = patch["parameters"]
            params.update(item_asset=dict(item), source_item_xy=list(start[:2]),
                          robot_clearance_xy_m=translated(params["robot_clearance_xy_m"]))
        elif patch["operation"] in ("robot_pose", "add_primitive", "add_dataset_object"):
            patch["position"] = translated(patch["position"])
            if patch.get("name") == companion["name"]:
                patch.update(category=companion["category"], model=companion["model"])
        elif patch["operation"] == "prepare_category_interaction":
            patch["source_region"] = room
            layout = patch["layout_parameters"]
            _bind_cover(layout["deformable_cover"], source_path, item)
            bind_parameters(layout["deformable_source_parameters"])
    target_name, companion_name = [category.replace("_", " ") for category in categories]
    qa = parameters["terminal_qa"]["questions"][0]
    qa["reference"]["value"] = [target_name, companion_name]
    replace_objective(task, f"Gently move the hand towel sideways to expose the covered objects. Pick up the "
                      f"{target_name} and place it on the blue-rimmed delivery tray. Leave the other object "
                      "on its starting support.")
    task["public"].update(environment=f"The hand towel and delivery tray are in the furnished {room.replace('_', ' ')}.",
                          success_criteria=f"Use hand contact to uncover the {target_name} before lifting and "
                          "releasing it on the delivery tray. Preserve the other object on its starting support.")
    redrape = next(patch["parameters"] for patch in patches if patch.get("module") == _REDRAPE)
    source.update(scene=scene_model, room=room)
    metadata = json.loads(source["metadata_json"])
    camera = metadata["render"]["main_view"]["camera_pose"]
    for key in ("position", "target"):
        if key in camera:
            camera[key] = translated(camera[key])
    metadata["floor_name"] = floor
    source["metadata_json"] = json.dumps(metadata)
    base["source"] = _esi_source(source, alias, qa["question"], ", ".join(qa["reference"]["value"]), redrape)
    return base
