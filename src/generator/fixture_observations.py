"""Measure the declared mechanism on a development scene. Use worldleague template-fixture."""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from .layouts import array, describe_rooms


def _object_record(obj, seg):
    pos, quat = (array(v) for v in obj.get_position_orientation())
    return {"position": pos.tolist(), "quaternion_xyzw": quat.tolist(),
            "aabb": [array(v).tolist() for v in obj.aabb], "scale": array(obj.scale).tolist(),
            "category": obj.category, "model": getattr(obj, "model", None),
            "room": seg.get_room_instance_by_point(pos[:2])}


def _support_below(session, obj, contents):
    from omnigibson.utils.sampling_utils import raytest
    from worldleague.tasks.interaction_setup import support_contact_paths

    objects = {item.prim_path: item for item in session.env.scene.objects}
    for path in support_contact_paths(session, obj.name):
        if path in objects and objects[path].name not in contents:
            return objects[path]
    low, high = (array(v) for v in obj.aabb)
    xy = (low[:2] + high[:2]) / 2
    hits = raytest([*xy, float(low[2]) + .01], [*xy, float(low[2]) - 1.], only_closest=False)
    for hit in sorted(hits, key=lambda h: h["distance"]):
        path = hit["rigidBody"].rsplit("/", 1)[0]
        if path in objects and objects[path].name not in contents and hit["normal"][2] > 0:
            return objects[path]
    raise ValueError(f"No support surface measured under {obj.name}")


def _temporal(session):
    ctrl = session.temporal_phase_controller
    if hasattr(ctrl, "_generator_fixture_transition"):
        return ctrl._generator_fixture_transition
    before = ctrl.measure()
    # The owner-thread controller applies the source-defined external event.
    # This fixture has no agent actions or survey trajectory.
    ctrl.prepared_boundary = (0, 0)
    slots_before = dict(ctrl.active)
    ctrl.advance()
    after = ctrl.measure()
    result = {"phase_1": {"active": slots_before, "slots": before["slots"], "valid": before["valid"]},
              "phase_2": {"active": dict(ctrl.active), "slots": after["slots"], "valid": after["valid"]}}
    ctrl._generator_fixture_transition = result
    return result


def observe(session, task):
    """Read only role geometry, prepared room choices and facts needed by this task family."""
    scene = session.env.scene
    registry = lambda name: scene.object_registry("name", name)
    private = task.definition.private
    evaluation = private.evaluation
    p = evaluation.parameters
    bindings = {k: v.name for k, v in private.bindings.items()}
    bound = {k: registry(name) for k, name in bindings.items()}
    names = set(bindings.values())
    layout = p.get("layout", {})
    inventory = layout.get("added_inventory", []) + layout.get("native_inventory", [])
    names.update(row["support"] for row in inventory if row.get("support"))
    names.update(row["name"] for row in inventory)
    patches = task.definition.scene.variants[task.variant].patches
    for patch in patches:
        layout_params = getattr(patch, "parameters", {}).get("layout", {})
        for row in layout_params.get("supported_items", []):
            for key in ("support", "name"):
                if isinstance(row.get(key), str):
                    names.add(row[key])
    facts = {}
    op = evaluation.operation
    if op == "insert_or_verify_inside" and "obj_container" in bound and "obj_small" in bound:
        from omnigibson.object_states import Inside
        facts["initial_inside_native"] = bool(bound["obj_small"].states[Inside].get_value(bound["obj_container"]))
        support = _support_below(session, bound["obj_container"], set(bindings.values()))
        facts["support_name"] = support.name
        names.add(support.name)
    if op == "build_released_three_object_stack" or op == "ordered_grasp_lift_stack":
        contacts = {}
        for key, obj in bound.items():
            if obj is None or key == "floor" or obj.category in ("floors", "floor"):
                continue
            try:
                support = _support_below(session, obj, {obj.name})
            except ValueError:
                continue
            contacts[obj.name] = support.name
            names.add(support.name)
        facts["stack_supports"] = contacts
    if op == "select_pass_aperture":
        from worldleague.adapters.wia_dimensional import _aperture
        fixtures = {key: {"aabb_m": [array(v).tolist() for v in bound[key].aabb],
                          "quaternion_xyzw": array(bound[key].get_position_orientation()[1]).tolist()}
                    for key in p["aperture_bindings"].values()}
        aperture = _aperture(fixtures, p)
        if not aperture["accepted"]:
            raise ValueError("The fixture mouth does not have the declared axes and usable opening")
        facts["aperture"] = aperture["bounds"]
    if hasattr(session, "candidate_state"):
        state = session.candidate_state
        receipt = session.candidate_initialization_receipt
        facts.update(candidate_regions=state["regions"], candidate_slots=state["slots"],
                     candidate_placements=state["placements"], candidate_labels=receipt["object_markers"])
        names.update(v["support"] for v in state["regions"].values())
        contract = p["contract"]
        if p["prototype"] == "D2_DRAWER_MATCH":
            from worldleague.candidates.drawer_match import fixture_facts
            facts["drawer_match"] = fixture_facts(session, task)
        elif p["prototype"] == "H1":
            from pxr import UsdGeom
            package = registry(contract["selected"])
            pip = session.pipeline.og.sim.stage.GetPrimAtPath(str(package.root_link.prim_path) + "/candidate_evidence/pip_0")
            color = UsdGeom.Gprim(pip).GetDisplayColorAttr().Get()[0]
            facts["initial_package_mark"] = "red" if color[0] > color[1] else "green"
        elif p["prototype"] == "M3":
            from omnigibson.object_states import Inside
            residents = list(contract["content_by_unit"].values())
            facts["initial_refrigerator_contents"] = {unit: next((name for name in residents
                if registry(name).states[Inside].get_value(registry(unit))), None)
                for unit in contract["content_by_unit"]}
    if hasattr(session, "_redesigned_cloth_cover"):
        facts["cloth_cover"] = session._redesigned_cloth_cover
    config = {"operation": op, "bindings": bindings, "binding_keys": list(evaluation.binding_keys), "parameters": p}
    if evaluation.module.endswith(".wia_mirror"):
        from worldleague.adapters.wia_mirror import capture_initial_geometry
        native = capture_initial_geometry(session, config, bound)
        facts["mirror_geometry"] = {key: native[key] for key in ("camera", "optical_selection", "available")}
        anchor = p.get("anchor_key")
        if anchor in native["fixtures"]:
            facts["mirror_geometry"]["fixtures"] = {anchor: native["fixtures"][anchor]}
    if evaluation.module.endswith(".cognitive_mapping_regional_boundary"):
        from worldleague.adapters.cognitive_mapping_regional_boundary import (
            _anchor_state, _native_region_distances, _relation_evidence)
        from worldleague.adapters.cognitive_mapping_visit_reports import legacy_mapping_config
        cfg = legacy_mapping_config(config)
        facts["anchor_relation"] = _relation_evidence(session, cfg, bound)
        from .templates import declarations
        alternatives = declarations()["d2-locate-by-landmarks"]["alternative_anchors"].get(task.alias, {})
        candidates = {}
        for name in dict.fromkeys(row["name"] for choices in alternatives.values() for row in choices):
            obj = registry(name)
            if obj is None:
                continue
            state = _anchor_state(obj)
            settings = {**cfg["parameters"], "candidate_regions": list(scene.seg_map.room_ins_name_to_ins_id),
                        "expansion_ratio": .35, "expansion_min_m": .75}
            distances = _native_region_distances(scene, state, settings)
            containing = [(v["center_distance"], room) for room, v in distances.items() if v["bbox_distance"] == 0]
            assigned = min(containing)[1] if containing else scene.seg_map.get_room_instance_by_point(state["position"][:2])
            candidates[name] = {"assigned_region": assigned, "region_geometry": distances}
            names.add(name)
        facts["anchor_candidates"] = candidates
    objects = {}
    for name in sorted(names):
        obj = registry(name)
        if obj is not None:
            objects[name] = _object_record(obj, scene.seg_map)
    if op in ("select_pass_aperture", "sort_intrinsic_dimension"):
        for name in p["candidates"].values():
            obj = registry(name)
            pos, quat = (array(v) for v in obj.get_position_orientation())
            points = [array(link.collision_boundary_points_world) for link in obj.links.values()
                      if link.collision_boundary_points_world is not None]
            local = Rotation.from_quat(quat).inv().apply(np.concatenate(points) - pos)
            objects[name]["local_bounds_m"] = [local.min(axis=0).tolist(), local.max(axis=0).tolist()]
    if hasattr(session, "temporal_phase_controller"):
        facts["temporal_transition"] = _temporal(session)
    tray = registry(p["plate"]["name"]) if isinstance(p.get("plate"), dict) and "name" in p["plate"] else None
    rooms = describe_rooms(session, tray, vary_start=evaluation.module.endswith(".cognitive_mapping_regional_boundary"),
                           task_room=task.room_name)
    start, orientation = session.robot.get_position_orientation()
    record = {"alias": task.alias, "variant": task.variant, "layout": scene.scene_model, "room": task.room_name,
              "robot_start": array(start).tolist(), "robot_orientation": array(orientation).tolist(),
              "objects": objects, "facts": facts, "room_domains": rooms}
    # Some source adapters represent measured positions as numpy or torch arrays.
    return json.loads(json.dumps(record, default=lambda v: v.tolist()))
