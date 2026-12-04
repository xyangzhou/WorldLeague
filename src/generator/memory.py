"""Bind D5 and D6 mechanisms to native inventory sites.

Run the named fixtures with `worldleague template-fixture --definition FILE`.
"""

from __future__ import annotations

import math

import numpy as np

from .benchmark_choices import room_function, support_arrangement
from .scene_workspace import make_base, region_slot, start_pose, world_half_xy


ADAPTER = "worldleague.adapters.inventory_memory"
BRANCHES = {
    "d5-detect-unobserved-changes": tuple("change_" + name for name in (
        "no_change", "added", "removed", "moved", "replaced", "multiple")),
    "d5-collect-from-memory": ("history_pickup",),
    "d5-recall-tool-use": ("cleaning_use", "first_handled", "last_handled"),
    "d6-fulfill-sealed-orders": ("sealed_orders",),
    "d6-restore-after-delivery": ("restore_returned", "restore_clear"),
    "d6-refill-missing-stock": ("exposed_refill", "closed_refill"),
    "d6-move-fewest-obstacles": ("minimal_relocation",),
    "d6-select-fallback-destination": ("primary_available", "use_fallback"),
    "d6-schedule-exclusive-stations": ("exclusive_stations",),
}

# Required rectangle lengths across the support, a shared depth, and headroom.
# Lengths include the occupied footprints and space for the region labels.
WORKSPACES = {
    "cleaning_use": ((("cleaning_surface", .36), ("used", .16), ("clean", .16)), .25, .20),
    "first_handled": ((("tools", .33), ("delivery", .18)), .22, .24),
    "last_handled": ((("tools", .33), ("delivery", .18)), .22, .24),
    "sealed_orders": ((("stock", .40), ("order_a", .21), ("order_b", .21)), .28, .13),
    "restore_returned": ((("work", .19), ("storage", .18), ("delivery", .18), ("supply", .16)), .20, .13),
    "restore_clear": ((("work", .19), ("storage", .18), ("delivery", .18), ("supply", .16)), .20, .13),
    "exposed_refill": ((("stock", .33), ("supply", .24), ("removed", .15)), .29, .14),
    "closed_refill": ((("supply", .24), ("removed", .15)), .29, .14),
    "minimal_relocation": ((("blockers", .48), ("storage", .30), ("supply", .15)), .28, .16),
    "primary_available": ((("primary", .17), ("fallback", .17), ("supply", .30)), .22, .14),
    "use_fallback": ((("primary", .17), ("fallback", .17), ("supply", .30)), .22, .14),
    "exclusive_stations": ((("station_a", .17), ("station_b", .17), ("delivery", .28), ("supply", .28)), .26, .16),
}
WORKSPACE_ROLES = {
    "cleaning_use": ("used", "clean", "cleaning_surface"),
    "first_handled": ("delivery",),
    "last_handled": ("delivery",),
    "sealed_orders": ("stock", "order_a", "order_b"),
    "restore_returned": ("work", "delivery", "storage"),
    "restore_clear": ("work", "delivery", "storage"),
    "exposed_refill": ("stock", "supply"),
    "closed_refill": ("stock", "supply"),
    "minimal_relocation": ("target", "storage"),
    "primary_available": ("primary", "fallback"),
    "use_fallback": ("primary", "fallback"),
    "exclusive_stations": ("station_a", "station_b", "delivery"),
}
REGION_GAP_M = .025
STOCK_SIZE = {"mug": (.075, .074, .077), "bowl": (.077, .077, .048)}
TRANSFORM_SENSITIVE_LINKS = frozenset(("subpart", "particleapplier", "particlesource", "fluidsource", "fluidsink"))
EMITTER_ABILITIES = frozenset(("heatable", "flammable", "heatSource", "coldSource"))
SEALED_ASSETS = ("cola_bottle", "orange_juice_carton", "bottle_of_orange_juice")


def _profile_slots(site, branch):
    regions, depth, height = WORKSPACES[branch]
    half = world_half_xy(site)
    axis = int(half[1] > half[0])
    length = sum(width for _, width in regions) + (len(regions) - 1) * REGION_GAP_M
    headroom = site.get("headroom_m")
    if 2 * half[axis] < length or 2 * half[1 - axis] < depth or (headroom is not None and headroom < height):
        return None
    cursor = -length / 2
    slots = {}
    for name, width in regions:
        center = list(site["position"][:2])
        center[axis] += cursor + width / 2
        extent = [depth / 2, depth / 2]
        extent[axis] = width / 2
        slots[name] = region_slot(site, center, extent)
        cursor += width + REGION_GAP_M
    return slots, axis


def _compartments(room):
    for site in room["sites"]:
        if site["kind"] != "interior" or not site.get("approach_site_id"):
            continue
        opening = site["opening"]
        if (not opening["requires_opening"] or not opening["joints"]
                or site["evidence"].get("bottom_source") != "native_collision_geometry"
                or site["support_link"] in {joint["link"] for joint in opening["joints"]}):
            continue
        half = world_half_xy(site)
        if min(half) >= .105 and max(half) >= .126 and site["half_extents_m"][2] >= max(STOCK_SIZE["mug"][2], .08) / 2:
            yield site


def _has_emitter(row):
    return bool(EMITTER_ABILITIES.intersection(row["bddl_flags"])
                or TRANSFORM_SENSITIVE_LINKS.intersection(row["meta_links"]))


def _loadable_models(models, category):
    return [row for row in models.get(category, ()) if row.get("native_prim_type") == "rigid"
            and (not _has_emitter(row) or (row["dimensions_m"] and all(row["dimensions_m"])))]


def _asset_categories(spec):
    recipe = spec["recipe"]
    if recipe in ("unobserved_change", "history_collection"):
        return ("apple", "lemon", "pear"), ()
    if recipe == "usage_cue":
        return (spec["paired_tool_category"],), ()
    if recipe == "sealed_orders":
        return (), SEALED_ASSETS
    if recipe == "restore_after_delivery":
        return ("hardback",), spec["payload_assets"]
    if recipe == "refill_deficit":
        return (), spec["stock_categories"]
    if recipe == "minimal_relocation":
        return ("apple", "notepad"), spec["blocker_assets"]
    if recipe == "fallback_destination":
        return ("apple",), spec["payload_assets"]
    return spec["duration_choices_s"], ()


def choices(spec, scene_name, rooms, models_by_category):
    """Yield bindings of required measured site sizes across every input room."""
    required, alternatives = _asset_categories(spec)
    available = {category for category in (*required, *alternatives) if _loadable_models(models_by_category, category)}
    if not set(required) <= available or (alternatives and not available.intersection(alternatives)):
        return
    if spec["recipe"] in ("unobserved_change", "history_collection"):
        from .memory_history import choices as temporal_choices

        yield from temporal_choices(spec, scene_name, rooms, models_by_category)
        return
    for room_name, room in rooms.items():
        surfaces = [site for site in room["sites"]
                    if site["kind"] == "surface" and site.get("approach_site_id")]
        for branch in BRANCHES[spec["id"]]:
            for support in surfaces:
                fitted = _profile_slots(support, branch)
                if fitted is None:
                    continue
                slots, _ = fitted
                compartments = _compartments(room) if branch == "closed_refill" else (None,)
                for compartment in compartments:
                    roles = {role: support["parent"] for role in WORKSPACE_ROLES[branch]}
                    sites = {support["parent"]: support}
                    if compartment is not None:
                        if compartment["parent"] == support["parent"]:
                            continue
                        roles["stock"] = compartment["parent"]
                        sites[compartment["parent"]] = compartment
                    if spec["recipe"] == "refill_deficit":
                        stock_slot = region_slot(compartment) if compartment else slots["stock"]
                        if not _stock_options(spec, available, stock_slot, slots["supply"]):
                            continue
                    workspace = room_function(room_name) + " / " + support_arrangement(roles, sites)
                    calibration = "tool_order" if branch in ("first_handled", "last_handled") else branch
                    yield {"room": room_name, "workspace": workspace, "branch": branch, "calibration": calibration,
                           "support": support["id"], "compartment": compartment["id"] if compartment else None,
                           "start": support["approach_site_id"]}


def _asset(models, category, rng, name, size, model=None, **fields):
    pool = [row for row in _loadable_models(models, category) if model is None or row["model"] == model]
    if not pool:
        raise ValueError(f"Native pickup catalogue lacks {category}")
    selected = pool[int(rng.integers(len(pool)))] if model is None else pool[0]
    item = {"name": name, "category": category, "model": selected["model"], "size": list(size), **fields}
    # OmniGibson's Heated, OnFire and HeatSourceOrSink states create emitter nodes.
    if _has_emitter(selected):
        # Uniform scaling preserves authored emitter and part frame orthogonality.
        native_size = selected["dimensions_m"]
        scale = min(target / native for target, native in zip(size, native_size))
        item.update(scale=[scale] * 3, size=[scale * native for native in native_size])
    return item


def _cell_capacity(slot, size):
    return math.prod(math.floor(2 * half / (extent + .014)) for half, extent in zip(slot["half_xy"], size))


def _cells(slot, count, size):
    """Use the measured region to lay out supported, nonoverlapping objects."""
    spans = np.asarray(slot["half_xy"]) * 2
    pitch = np.asarray(size[:2]) + .014
    columns = np.floor(spans / pitch).astype(int)
    if np.any(columns < 1) or np.prod(columns) < count:
        raise ValueError("The support cannot contain the declared starting inventory.")
    return [[float((i % columns[0] - (columns[0] - 1) / 2) * pitch[0]),
             float((i // columns[0] - (math.ceil(count / columns[0]) - 1) / 2) * pitch[1])]
            for i in range(count)]


def _axis_offset(axis, along, across=0.):
    return [along, across] if axis == 0 else [across, along]


class Workspace:
    """The measured slots and generated physical items for one candidate scene."""

    def __init__(self, scene, room, support, start, slots, axis, models, rng):
        self.axis, self.models, self.rng = axis, models, rng
        self.data = {"scene_model": scene, "room": room, "fixture": support, "robot_start": start,
                     "placement_slots": [], "regions": {}, "objects": [], "condition": {}}
        for name, slot in slots.items():
            self.region(name, slot)

    def region(self, name, slot):
        self.data["regions"][name] = len(self.data["placement_slots"])
        self.data["placement_slots"].append(slot)

    def slot(self, region):
        return self.data["placement_slots"][self.data["regions"][region]]

    def item(self, name, category, size, region, offset=None, **fields):
        item = _asset(self.models, category, self.rng, name, size, slot=self.data["regions"][region],
                      offset=[0., 0.] if offset is None else offset, **fields)
        self.data["objects"].append(item)
        return item

    def pick(self, values):
        return values[int(self.rng.integers(len(values)))]


def _usage(spec, branch, work):
    category = spec["paired_tool_category"]
    source = "cleaning_surface" if branch == "cleaning_use" else "tools"
    tools = ["sponge_a", "sponge_b"]
    # Matching tools keep the order/use event as the distinguishing cue.
    model = None
    for index, name in enumerate(tools):
        item = work.item(name, category, (.085, .06, .025), source,
                         _axis_offset(work.axis, (-1 if index == 0 else 1) * .105), model=model)
        model = model or item["model"]
    order = list(map(str, work.rng.permutation(tools)))
    contract = {"tools": tools, "protected": []}
    if branch == "cleaning_use":
        contract.update(used_tool=order[0], used_region="used", clean_region="clean")
        return "M1", contract, ("Watch the cleaning sequence. Move the sponge that wiped the surface to USED "
                                "and the other sponge to CLEAN.")
    request = "first" if branch == "first_handled" else "last"
    contract.update(tool_order=request, handling_sequence=order, destination="delivery")
    return "M1", contract, (f"Watch the two sponges being lifted and returned. Deliver the sponge handled {request} "
                            "to DELIVERY. Leave its counterpart at its original location.")


def _sealed(spec, branch, work):
    category = work.pick([c for c in SEALED_ASSETS if _loadable_models(work.models, c)])
    size = (.071, .068, .105)
    names = [f"sealed_unit_{i}" for i in range(1, 6)]
    demands = {"order_a": 5, "order_b": 6}
    groups = work.pick(spec["order_group_sizes"])
    permutation = list(map(str, work.rng.permutation(names)))
    low, high = spec["quantity_units"]
    units = {}
    index = 0
    for total, count in zip(demands.values(), groups):
        group = permutation[index:index + count]
        if count == 2:
            first = int(work.rng.integers(max(low, total - high), min(high, total - low) + 1))
            units.update(zip(group, (first, total - first)))
        else:
            units[group[0]] = total
        index += count
    units.update((name, int(work.rng.integers(low, high + 1))) for name in permutation[index:])
    for name, offset in zip(names, _cells(work.slot("stock"), len(names), size)):
        work.item(name, category, size, "stock", offset, quantity=units[name])
    return "M2", {"units": units, "orders": demands, "stock_region": "stock"}, (
        "Read the quantities on the sealed packages. Deliver exactly 5 units to ORDER A and 6 units to ORDER B. "
        "Each package must stay whole and can contribute to one order. Leave remaining packages in STOCK.")


def _restore(spec, branch, work):
    payload = work.pick([c for c in spec["payload_assets"] if _loadable_models(work.models, c)])
    size = work.pick(spec["obstruction_footprints"])
    work.item("payload", payload, spec["payload_assets"][payload], "supply")
    work.item("obstruction", "hardback", size, "work")
    return "H2", {"payload": "payload", "obstruction": "obstruction", "work_region": "work", "storage": "storage",
                  "delivery": "delivery", "disturbance": branch == "restore_returned", "protected": []}, (
        f"Clear WORK by placing the book in STORAGE, then move the {payload.replace('_', ' ')} to DELIVERY. "
        "Inspect WORK again after delivery. If the book has returned, move it back to STORAGE. "
        "Finish with WORK clear and the delivered item still in DELIVERY.")


def _stock_options(spec, available, stock, supply):
    options = []
    for category in spec["stock_categories"]:
        if category not in available:
            continue
        size = STOCK_SIZE[category]
        stock_capacity = _cell_capacity(stock, size)
        supply_capacity = _cell_capacity(supply, size)
        options.extend((category, counts) for counts in spec["stock_configurations"]
                       if max(counts["initial"], counts["minimum"]) <= stock_capacity
                       and max(0, counts["minimum"] - counts["initial"] + 1) <= counts["supply"] <= supply_capacity)
    return options


def _stock(spec, branch, work):
    available = [category for category in spec["stock_categories"] if _loadable_models(work.models, category)]
    category, counts = work.pick(_stock_options(spec, available, work.slot("stock"), work.slot("supply")))
    size = STOCK_SIZE[category]
    stocked, supply = counts["initial"], counts["supply"]
    names = []
    for region, count in (("stock", stocked), ("supply", supply)):
        for offset in _cells(work.slot(region), count, size):
            name = f"stock_unit_{len(names) + 1}"
            names.append(name)
            work.item(name, category, size, region, offset)
    closed = branch == "closed_refill"
    contract = {"stock": names, "stock_region": "stock", "supply_region": "supply", "removal_region": "removed",
                "target_count": counts["minimum"], "requires_revision_event": True, "initial_stock": stocked,
                "stock_visibility": "closed" if closed else "exposed", "removal_item": names[stocked - 1],
                "supply": names[stocked:], "protected": []}
    if closed:
        contract["compartment"] = work.slot("stock")["support"]
    opening = "Open the compartment marked STOCK, then count the units inside." if closed else "Count the units in STOCK."
    noun = category if counts["minimum"] == 1 else category + "s"
    return "H3", contract, (
        f"One unit was removed before your turn. {opening} Keep at least {counts['minimum']} {noun} in STOCK. "
        "Transfer only the number needed from SUPPLY. Leave the removed unit in REMOVED.")


def _relocate(spec, branch, work):
    axis = work.axis
    source = work.slot("blockers")
    target = {**source, "half_xy": _axis_offset(axis, .103, .10)}
    work.region("target", target)
    work.item("payload", "apple", (.079, .074, .074), "supply")
    category = work.pick([c for c in spec["blocker_assets"] if _loadable_models(work.models, c)])
    size = spec["blocker_assets"][category]
    blocker_names = [f"blocker_{i}" for i in range(1, 4)]
    blockers = [work.item(name, category, size, "blockers") for name in blocker_names]
    halves = [item["size"][axis] / 2 for item in blockers]
    edge = target["half_xy"][axis]
    outside = [edge + half + .02 for half in halves]
    inner_separation = (halves[0] + halves[1] + .02) / 2
    across = [-outside[0], 0., outside[2]] if work.rng.integers(2) == 0 else [-inner_separation, inner_separation, outside[2]]
    offsets = [_axis_offset(axis, value, 0.) for value in across]
    for item, offset in zip(blockers, offsets):
        item["offset"] = offset
    work.item("anchor", "notepad", (.057, .066, .013), "blockers", _axis_offset(axis, -.175, .085))
    needed = [item["name"] for item in blockers if all(
        abs(item["offset"][index]) < target["half_xy"][index] + item["size"][index] / 2
        for index in range(2)
    )]
    return "H4", {"target": "payload", "target_region": "target", "storage_region": "storage",
                  "blockers": blocker_names, "anchors": ["anchor"], "required_clearance_relocations": len(needed),
                  "required_clearance_blockers": needed}, (
        "Place the apple fully in TARGET. Move only the bottles that overlap TARGET to STORAGE. "
        "Leave all other objects at their starting positions, then release the apple and withdraw your hands.")


def _fallback(spec, branch, work):
    category = work.pick([c for c in spec["payload_assets"] if _loadable_models(work.models, c)])
    available = branch == "primary_available"
    work.item("payload", category, spec["payload_assets"][category], "supply", _axis_offset(work.axis, -.065))
    work.item("resident", "apple", (.075, .075, .075), "supply" if available else "primary",
              _axis_offset(work.axis, .065) if available else None)
    return "H5", {"payload": "payload", "resident": "resident", "primary": "primary", "fallback": "fallback",
                  "primary_available": available, "measure_primary_availability": True, "protected": []}, (
        f"Inspect PRIMARY. Put the {category.replace('_', ' ')} there if it is free. "
        "If PRIMARY is occupied, use FALLBACK. Leave the apple where it is.")


def _stations(spec, branch, work):
    categories = list(spec["duration_choices_s"])
    size = (.075, .074, .082)
    special = work.pick(categories)
    jobs = {}
    for category, offset in zip(categories, _cells(work.slot("supply"), len(categories), size)):
        work.item(category, category, size, "supply", offset)
        jobs[category] = {"station": "station_b" if category == special else "station_a",
                          "duration_s": float(work.pick(spec["duration_choices_s"][category]))}
    instructions = ", ".join(f"{name} {job['duration_s']:g} s at {job['station'].replace('_', ' ').upper()}"
                             for name, job in jobs.items())
    return "M4", {"jobs": jobs, "handling_s": 4., "deadline_s": 180., "delivery_region": "delivery"}, (
        "Finish processing and delivering all three jobs as early as possible. "
        f"The requirements are {instructions}. Grasp and carry each job to its station. "
        "Only one job can use a station at a time. Removing it before its required time resets processing. "
        "After processing, grasp it again and carry it to DELIVERY. Finish within 180 simulation seconds.")


RECIPES = {"usage_cue": _usage, "sealed_orders": _sealed, "restore_after_delivery": _restore,
           "refill_deficit": _stock, "minimal_relocation": _relocate, "fallback_destination": _fallback,
           "exclusive_stations": _stations}


def _primary_occupancy(work, contract):
    primary = work.slot(contract["primary"])
    candidate = next(item for item in work.data["objects"] if item["name"] == contract["resident"])
    start = work.data["placement_slots"][candidate["slot"]]["center"]
    return all(abs(start[axis] + candidate["offset"][axis] - primary["center"][axis])
               < primary["half_xy"][axis] + candidate["size"][axis] / 2 for axis in range(2))


def build(spec, scene_name, rooms, choice, models, rng, alias):
    """Build a loadable scene, public task and bound native scoring contract."""
    if spec["recipe"] in ("unobserved_change", "history_collection"):
        from .memory_history import build as build_history

        return build_history(spec, scene_name, rooms, choice, models, rng, alias)
    room = choice["room"]
    sites = {site["id"]: site for site in rooms[room]["sites"]}
    support = sites[choice["support"]]
    slots, axis = _profile_slots(support, choice["branch"])
    if choice["compartment"]:
        site = sites[choice["compartment"]]
        opening = site["opening"]
        approach = sites[site["approach_site_id"]]
        front_offset = np.asarray(approach["position"][:2]) - np.asarray(site["position"][:2])
        front_axis = int(np.argmax(np.abs(front_offset)))
        sign = 1 if front_offset[front_axis] > 0 else -1
        front = {"axis": front_axis, "sign": sign,
                 "edge_m": site["parent_bounds_xy_m"][int(sign > 0)][front_axis]}
        view = start_pose(approach)
        dx, dy = (current - start for current, start in zip(site["position"][:2], view["position"][:2]))
        yaw = math.atan2(dy, dx)
        view["orientation"] = [0., 0., math.sin(yaw / 2), math.cos(yaw / 2)]
        slots["stock"] = {**region_slot(site), "opening": opening, "label_front": front, "inspection_pose": view}
    start = start_pose(sites[choice["start"]])
    focus = {"first_handled": "tools", "last_handled": "tools", "primary_available": "primary",
             "use_fallback": "primary", "restore_returned": "work", "restore_clear": "work"}.get(choice["branch"])
    if focus:
        x, y = (target - current for target, current in zip(slots[focus]["center"][:2], start["position"][:2]))
        yaw = math.atan2(y, x)
        start["orientation"] = [0., 0., math.sin(yaw / 2), math.cos(yaw / 2)]
    work = Workspace(scene_name, room, support["parent"], start, slots, axis, models, rng)
    operation, contract, objective = RECIPES[spec["recipe"]](spec, choice["branch"], work)
    params = {**work.data, "prototype": operation, "contract": contract, "objective": objective}
    if "primary_occupancy" in spec["predicates"] and _primary_occupancy(work, contract) == contract["primary_available"]:
        return None, params, "primary_occupancy"
    if operation == "H5":
        params["terminal_qa"] = {"questions": [
            {"id": "primary_available", "question": "Was PRIMARY free before delivery?",
             "schema": {"type": "boolean"}, "time": "initial",
             "reference": {"kind": "value", "path": ["action_cost", "primary_available"]}},
        ]}
    bindings = {item["name"]: {key: item[key] for key in ("name", "category", "model")} for item in params["objects"]}
    base = make_base(spec, scene_name, room, alias, start, objective=objective,
                     success="Complete the instructed transfers and leave the objects released on their specified supports.",
                     bindings=bindings, module=ADAPTER, operation=operation, parameters=params)
    return base, params, None


def example(spec, choice, params):
    """Describe one symbolic solution after the candidate is accepted."""
    from .memory_examples import example as candidate_example

    return candidate_example(spec, choice, params)


def probe(session, task, choice):
    """Read native fixture evidence using the installed scene adapter."""
    from .fixture_memory import probe as observe

    return observe(session, task, choice)
