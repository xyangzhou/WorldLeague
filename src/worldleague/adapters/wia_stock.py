"""Initialize the native stock shelf or articulated compartment for H3.

Run a named stock fixture with worldleague template-fixture --definition FILE.
"""

from copy import deepcopy

import numpy as np

from worldleague.adapters import interactiveworld_candidates as candidate
from worldleague.adapters.active_layout import _support_ray_surface


create_evaluator = candidate.create_evaluator
postprocess_joint_world = candidate.postprocess_joint_world


def configure_scene(config, parameters):
    receipt = candidate.configure_scene(config, parameters)
    for item in config["objects"]:
        if not item["name"].startswith("zone_"):
            # The general initializer settles the native furniture before the
            # stock units are placed into their measured cells.
            item["position"][2] = 12.
    return receipt


def _closed_region(session, contract):
    from omnigibson.object_states import Open
    from scipy.spatial.transform import Rotation

    lookup = session.env.scene.object_registry
    unit = lookup("name", contract["compartment"])
    state = unit.states[Open]
    if state.get_value() and not state.set_value(False, fully=True):
        raise ValueError("The native compartment did not close during initialization.")
    low, high = [candidate.arr(value).astype(float) for value in unit.aabb]
    center = (low + high) / 2
    depth = float(high[2] - low[2])
    front = Rotation.from_quat(candidate.arr(unit.get_position_orientation()[1])).apply([1., 0., 0.])
    axis = int(np.argmax(np.abs(front[:2])))
    sign = 1 if front[axis] > 0 else -1
    orientation = {"axis": axis, "sign": sign, "edge_m": float((high if sign > 0 else low)[axis])}
    if not state.set_value(True, fully=True):
        raise ValueError("The native compartment did not open during shelf measurement.")
    session.pipeline.og.sim.step()
    ray = _support_ray_surface(
        unit, unit, [*center[:2], float(low[2] + .58 * depth)],
        [*center[:2], float(low[2] + .21 * depth)], "stock_compartment_interior",
    )
    surface = ray["surface_z_m"]
    span = np.minimum((high[:2] - low[:2]) * .64, [.49, .49])
    bounds = [[*(center[:2] - span / 2), surface], [*(center[:2] + span / 2), surface]]
    return {"aabb": bounds, "support": unit.name, "support_z": surface, "support_aabb": [low.tolist(), high.tolist()],
            "interior": True, "requires_open_doors": True, "label_front": orientation}, unit


def _cell_centers(region, count, unit_size):
    bounds = np.asarray(region["aabb"])
    low, high = bounds[0, :2], bounds[1, :2]
    allowed = high - low - unit_size[:2] - .024
    if np.min(allowed) < 0:
        raise ValueError("The measured stock or supply region cannot contain the merchandise.")
    along = int(np.argmax(allowed))
    across = 1 - along
    center = (low + high) / 2
    if count == 1:
        return [center]
    spacing = float(unit_size[along] + .023)
    if allowed[along] + 1e-9 >= spacing * (count - 1):
        cells = np.repeat(center[None, :], count, axis=0)
        cells[:, along] += (np.arange(count) - (count - 1) / 2) * spacing
        return cells
    step = np.asarray(unit_size[:2]) + .023
    if count <= 4 and np.all(allowed >= step - 1e-9):
        offsets = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
        return [center + np.asarray(pair) * step / 2 for pair in offsets[:count]]
    raise ValueError("The measured stock or supply region has insufficient nonoverlapping cells.")


def _place_units(session, parameters):
    from omnigibson.object_states import Open
    import torch
    from worldleague.candidates.labels import add_region_labels

    sim = session.pipeline.og.sim
    lookup = session.env.scene.object_registry
    state = session.candidate_state
    contract = parameters["contract"]
    stock_name, supply_name = contract["stock_region"], contract["supply_region"]
    stock_unit = None
    if contract["stock_visibility"] == "closed":
        state["regions"][stock_name], stock_unit = _closed_region(session, contract)
        stock_region = state["regions"][stock_name]
        zone = lookup("name", f"zone_{stock_name}")
        bounds = np.asarray(stock_region["aabb"])
        zone.scale = torch.tensor([*(bounds[1, :2] - bounds[0, :2]), .001], dtype=torch.float32)
        candidate._set(zone, [*bounds[:, :2].mean(axis=0), stock_region["support_z"] + .001])
        for link in zone.links.values():
            for mesh in link.visual_meshes.values():
                mesh.color = torch.tensor([.15, .4, .9])
        session.candidate_initialization_receipt["stock_label"] = add_region_labels(
            session, {stock_name: stock_region}, session.label_textures.name,
        )
    supply_units = set(contract["supply"])
    measured = {}
    for region_name, specs in (
        (stock_name, [spec for spec in parameters["objects"] if spec["name"] not in supply_units]),
        (supply_name, [spec for spec in parameters["objects"] if spec["name"] in supply_units]),
    ):
        region = state["regions"][region_name]
        support = lookup("name", region["support"])
        size = np.max([spec["size"] for spec in specs], axis=0)
        capacity = max(len(specs), contract["target_count"]) if region_name == stock_name else len(specs)
        centers = _cell_centers(region, capacity, size)
        for spec, xy in zip(specs, centers):
            obj = lookup("name", spec["name"])
            z = region["support_z"]
            ray = _support_ray_surface(obj, support, [*xy, z + .075], [*xy, z - .075], "stock_cell")
            surface = ray["surface_z_m"]
            candidate._set(obj, [*xy, surface + size[2] / 2 + .025], [0., 0., 0., 1.])
            # Fabric AABBs update at the native step boundary, after this move.
            sim.step()
            position = candidate.arr(obj.get_position_orientation()[0]).copy()
            position[:2] += xy - candidate.arr(obj.aabb_center)[:2]
            position[2] += surface - candidate.arr(obj.aabb[0])[2] + .002
            candidate._set(obj, position)
            state["placements"][obj.name] = {"support": support.name, "region": region_name,
                                              "slot": spec["slot"]}
            measured[obj.name] = [*xy, surface]
    if stock_unit is not None:
        if not stock_unit.states[Open].set_value(False, fully=True):
            raise ValueError("The native compartment did not close after stocking.")
        if stock_unit.states[Open].get_value():
            raise ValueError("Stock must start hidden behind the closed native door.")
    for _ in range(30):
        sim.step()
    return measured


def initialize_scene(session, parameters):
    base = deepcopy(parameters)
    base["objects"] = []
    if parameters["contract"]["stock_visibility"] == "closed":
        del base["regions"][parameters["contract"]["stock_region"]]
    receipt = candidate.initialize_scene(session, base)
    receipt["stock_cells"] = _place_units(session, parameters)
    session.candidate_state["parameters"] = deepcopy(parameters)
    if parameters["contract"]["stock_visibility"] == "closed":
        receipt["stock_compartment"] = parameters["contract"]["compartment"]
    return receipt
