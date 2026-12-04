"""Place candidate-task roles on inventory sites. Run through worldleague scene TASK."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import active_layout
from .interactiveworld_candidates import _marks, _set, arr, create_evaluator, postprocess_joint_world


def placement_slots(parameters):
    return parameters["placement_slots"] if "placement_slots" in parameters else parameters["v3_slots"]


def robot_start(parameters):
    return parameters["robot_start"] if "robot_start" in parameters else parameters["v3_start"]


def configure_scene(config, parameters):
    objects = []
    slots = placement_slots(parameters)
    for item in parameters["objects"]:
        center = slots[item["slot"]]["center"]
        obj = {"name": item["name"], "position": [*center[:2], center[2] + 1.0], "orientation": [0., 0., 0., 1.],
               "fixed_base": item.get("fixed", False), "visual_only": False}
        if item.get("category"):
            obj.update(type="DatasetObject", category=item["category"], model=item["model"])
            if "scale" in item:
                obj["scale"] = item["scale"]
            else:
                obj["bounding_box"] = item["size"]
        else:
            obj.update(type="PrimitiveObject", primitive_type="Cube", category="object", size=1.,
                       scale=item["size"], rgba=[.75, .73, .65, 1.])
        objects.append(obj)
    for name, index in parameters["regions"].items():
        slot = slots[index]
        color = [.9, .65, .15] if name in ("quarantine", "storage", "supply", "fallback", "used") else [.15, .4, .9]
        objects.append({"type": "PrimitiveObject", "primitive_type": "Cube", "category": "object", "name": "zone_" + name,
                        "size": 1., "scale": [*(2 * np.asarray(slot["half_xy"])).tolist(), .001],
                        "fixed_base": True, "visual_only": True, "rgba": [*color, .35],
                        "position": [*slot["center"][:2], slot["center"][2] + .001],
                        "orientation": [0., 0., 0., 1.]})
    layout = {"scene_model": parameters["scene_model"], "rooms": parameters.get("rooms") or [parameters["room"]],
              "robot_start": robot_start(parameters), "objects": objects}
    return active_layout.configure_scene(config, {"layout": layout, "revision": "inventory_sites"})


def initialize_scene(session, parameters):
    from worldleague.candidates.labels import add_region_labels

    sim = session.pipeline.og.sim
    lookup = session.env.scene.object_registry
    slots = []
    for source in placement_slots(parameters):
        x, y, z = source["center"]
        hx, hy = source["half_xy"]
        slots.append({**source, "aabb": [[x - hx, y - hy, z], [x + hx, y + hy, z]]})
    placement = {}
    for item in parameters["objects"]:
        slot = slots[item["slot"]]
        offset = np.asarray(item.get("offset", [0., 0.]))
        xy = np.asarray(slot["center"][:2]) + offset
        obj = lookup("name", item["name"])
        yaw = item.get("yaw_rad", 0.)
        orientation = [0., 0., float(np.sin(yaw / 2)), float(np.cos(yaw / 2))]
        _set(obj, [*xy, slot["center"][2] + item["size"][2] / 2 + .015], orientation)
        sim.step()
        pos = arr(obj.get_position_orientation()[0]).copy()
        pos[:2] += xy - arr(obj.aabb_center)[:2]
        pos[2] += slot["center"][2] - float(arr(obj.aabb[0])[2]) + .002
        _set(obj, pos, orientation)
        placement[item["name"]] = {"support": slot["support"], "slot": item["slot"]}
    start = robot_start(parameters)
    _set(session.robot, start["position"], start["orientation"])
    regions = {}
    for name, index in parameters["regions"].items():
        slot = slots[index]
        parent = lookup("name", slot["support"])
        region = {"support": parent.name, "aabb": slot["aabb"], "support_z": slot["center"][2],
                  "support_aabb": [arr(v).tolist() for v in parent.aabb]}
        if slot.get("interior"):
            region.update(interior=True, requires_open_doors=True, doors_open=False)
        if slot.get("label_front"):
            region["label_front"] = slot["label_front"]
        regions[name] = region
    session.candidate_state = {"parameters": deepcopy(parameters), "regions": regions, "placements": placement,
                               "slots": slots, "floor_z": 0., "events": [], "observed": []}
    for _ in range(30):
        sim.step()
    for sensor in session.robot.sensors.values():
        if "rgb" in sensor.modalities and "seg_instance" not in sensor.modalities:
            sensor.add_modality("seg_instance")
    session.label_textures = TemporaryDirectory(prefix="worldleague-labels-")
    label_dir = Path(session.label_textures.name)
    receipt = {"selected_native_fixture": parameters["fixture"], "requested_native_fixture": parameters["fixture"],
               "object_markers": _marks(session, parameters, label_dir),
               "labels": add_region_labels(session, regions, label_dir)}
    session.candidate_initialization_receipt = receipt
    return receipt
