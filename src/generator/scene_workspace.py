"""Assemble scene-first tasks. Use make_base() from a template's build function."""

import math

from .collection_layout import _esi_source


TRACKS = {"D1": ("WorldSeek", "Navigation"), "D2": ("WorldSeek", "Goal grounding"),
          "D3": ("WorldShape", "Geometry"), "D4": ("WorldShape", "Physics"),
          "D5": ("WorldShift", "Temporal memory"), "D6": ("WorldShift", "Constraint management")}
CAPABILITIES = ["base_translation", "base_rotation", "ee_translation", "ee_rotation", "gripper", "trunk_height"]


def start_pose(site):
    yaw = site.get("yaw", site.get("yaw_rad", 0.0))
    return {"position": list(site["position"]), "orientation": [0., 0., math.sin(yaw / 2), math.cos(yaw / 2)]}


def make_base(spec, scene_name, room, alias, start, *, objective, success, bindings, module, operation,
              parameters, patches=None, constraints=(), environment=None, defaults=None,
              source=None, source_room=None, capabilities=None, binding_keys=None):
    """Bind an inventory workspace to a native evaluator and the regular loader contracts."""
    variant = "adapted"
    source_room = source_room or room
    if source is None:
        source = _esi_source(alias, scene_name, start, room, task_type=spec["recipe"], source_room=source_room,
                             question=objective)
    source_path = f'{source["big_task"]}/{source["small_task"]}/{scene_name}/{source_room}/{alias}.json'
    row = {"alias": alias, "track": TRACKS[spec["dimension"]][0], "dimension": spec["dimension"],
           "dimension_name": TRACKS[spec["dimension"]][1], "task_id": alias, "variant": variant, "room": room,
           "task_file": f"tasks/{alias}.yaml", "scene_file": f"scenes/{alias}.yaml",
           "release_support_edges": spec.get("release_support_edges", True)}
    public = {"objective": objective, "success_criteria": success, "constraints": list(constraints),
              "environment": environment or f'The robot is in the furnished {scene_name.replace("_", " ")} layout.'}
    evaluation = {"type": "category_operation", "module": module, "operation": operation,
                  "binding_keys": list(bindings) if binding_keys is None else list(binding_keys),
                  "parameters": parameters}
    task = {"kind": "category_robot_task", "id": alias, "version": 3, "status": "ready", "public": public,
            "requirements": {"capabilities": CAPABILITIES if capabilities is None else capabilities},
            "private": {"bindings": bindings, "evaluation": evaluation}, "defaults": {"seed": 0, **(defaults or {})},
            "scene_file": row["scene_file"]}
    if patches is None:
        patches = [{"operation": "category_initialization", "module": module,
                    "phase": phase, "parameters": parameters} for phase in ("before_construction", "after_postprocessing")]
    else:
        patches = list(patches)
    if scene_name == "grocery_store_convenience":
        # The furnished drink dispenser cannot initialize its particle emitter at the installed scale.
        patches.append({"operation": "category_initialization", "phase": "before_construction",
                        "module": "worldleague.adapters.wia_background",
                        "parameters": {"expected_scene": scene_name, "mode": "omit_background_categories",
                                       "categories": ["drink_dispenser"]}})
    scene = {"source": {"provider": "esi", "json": source_path},
             "scene": {"policy": "native_then_minimal_patch_else_skip", "variants": {variant: {"patches": patches}}}}
    return {"template": spec["id"], "row": row, "task": task, "scene": scene, "source": source}


def world_half_xy(site):
    """Axis-aligned rectangle inscribed in the measured, yaw-oriented site patch."""
    x, y = site["half_extents_m"][:2]
    if min(x, y) == 0:
        return [0., 0.]
    yaw = site["yaw_rad"]
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    a, b = (x, y) if c >= s else (y, x)
    scale = min(x / (c * a + s * b), y / (s * a + c * b))
    return [a * scale, b * scale]


def region_slot(site, center_xy=None, half_xy=None):
    """Create a candidate reducer region on the bound collision surface or compartment floor."""
    xy = site["position"][:2] if center_xy is None else center_xy
    z = site.get("support_z_m", site.get("bottom_z_m", site["position"][2]))
    return {"support": site["parent"], "center": [*xy, z],
            "half_xy": world_half_xy(site) if half_xy is None else list(half_xy),
            "interior": site["kind"] == "interior", "site_id": site["id"]}
