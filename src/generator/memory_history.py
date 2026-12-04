"""Bind the history survey and unobserved comparison tasks to furnished sites.

Run through `worldleague template-fixture --definition FILE` or the sampler.
"""

from __future__ import annotations

from collections import defaultdict
import math

from .benchmark_choices import room_function
from .scene_workspace import make_base, region_slot, start_pose, world_half_xy
from .memory import ADAPTER, BRANCHES, Workspace, _asset, _axis_offset


ITEM_SIZE = (.066, .06, .069)
COMPARE_REGIONS = ("box_a", "box_b", "box_c")
TRAY_ENVELOPE = (.196, .188, .038)
TRAY_TABLE_SPAN = (.46, .69)
TRANSFER_EVENTS = {
    "no_change": ({}, {}),
    "added": ({"new_item": "box_c"}, {"new_item": "removed"}),
    "removed": ({"original_a": None}, {"spare_a": "box_a"}),
    "moved": ({"original_b": "box_c"}, {"original_b": "box_b"}),
    "replaced": ({"original_a": None, "new_item": "box_a"}, {"new_item": "removed", "spare_a": "box_a"}),
    "multiple": ({"original_a": None, "original_b": "box_c", "new_item": "box_b"},
                 {"new_item": "removed", "original_b": "box_b", "spare_a": "box_a"}),
}


def _flat(site, span):
    if site["kind"] != "surface" or not site.get("approach_site_id"):
        return False
    half = sorted(world_half_xy(site))
    headroom = site.get("headroom_m")
    return (half[0] >= min(span) / 2 and half[1] >= max(span) / 2
            and (headroom is None or headroom >= .11))


def _room_sites(rooms, name, connected=False):
    names = [name, *rooms[name]["connected_rooms"]] if connected else [name]
    return {site["id"]: site for room in names for site in rooms[room]["sites"]}


def _distinct_supports(sites):
    by_parent = defaultdict(list)
    for site in sites:
        by_parent[site["parent"]].append(site["id"])
    return list(by_parent.values())


def _open_compartment(site):
    if site["kind"] != "interior" or not site.get("approach_site_id"):
        return False
    return (not site["opening"]["requires_opening"]
            and site["evidence"].get("bottom_source") == "native_collision_geometry"
            and min(world_half_xy(site)) >= .055 and site["half_extents_m"][2] >= ITEM_SIZE[2] / 2)


def _comparison_tray_models(models):
    usable = []
    for item in models.get("tray", ()):
        dimensions = item.get("dimensions_m")
        if not dimensions or not all(dimensions) or "fillable" not in item["meta_links"]:
            continue
        scale = min(limit / extent for limit, extent in zip(TRAY_ENVELOPE, dimensions))
        if all(scale * dimensions[axis] >= .145 for axis in range(2)):
            usable.append(item["model"])
    return usable


def choices(spec, scene_name, rooms, models):
    tray_models = _comparison_tray_models(models) if spec["recipe"] == "unobserved_change" else ()
    for room_name in rooms:
        collection = spec["recipe"] == "history_collection"
        sites = _room_sites(rooms, room_name, connected=collection)
        if collection:
            source_groups = _distinct_supports(site for site in sites.values() if _flat(site, (.14, .14)))
            for receiving in sites.values():
                if receiving["room"] != room_name or not _flat(receiving, (.24, .27)):
                    continue
                groups = [group for group in source_groups if sites[group[0]]["parent"] != receiving["parent"]]
                if len(groups) >= min(spec["inventory_sizes"]):
                    yield {"room": room_name, "workspace": room_function(room_name) + " / inspection shelves and collection bins",
                           "branch": "history_pickup", "sources": groups, "destination": receiving["id"]}
        else:
            groups = _distinct_supports(site for site in sites.values() if _open_compartment(site))
            for supply in sites.values():
                if _flat(supply, TRAY_TABLE_SPAN) and tray_models:
                    for branch in BRANCHES[spec["id"]]:
                        yield {"room": room_name, "workspace": room_function(room_name) + " / comparison boxes and spares",
                               "branch": branch, "calibration": branch + "_tabletop",
                               "comparison_style": "tabletop", "support": supply["id"],
                               "start": supply["approach_site_id"], "supply": supply["id"]}
                if not _flat(supply, (.24, .49)):
                    continue
                eligible = [group for group in groups if sites[group[0]]["parent"] != supply["parent"]]
                if len(eligible) < len(COMPARE_REGIONS):
                    continue
                for branch in BRANCHES[spec["id"]]:
                    yield {"room": room_name, "workspace": room_function(room_name) + " / comparison boxes and spares",
                           "branch": branch, "compartments": eligible, "supply": supply["id"]}


def _select_groups(groups, count, rng):
    selected = rng.choice(len(groups), size=count, replace=False)
    return [groups[index][int(rng.integers(len(groups[index])))] for index in selected]


def _facing_pose(approach, target):
    pose = start_pose(approach)
    dx, dy = (current - start for current, start in zip(target[:2], pose["position"][:2]))
    yaw = math.atan2(dy, dx)
    pose["orientation"] = [0., 0., math.sin(yaw / 2), math.cos(yaw / 2)]
    return pose


def _front_inspection_slot(site, approach):
    center = list(site["position"][:2])
    half = world_half_xy(site)
    displacement = [view - surface for view, surface in zip(approach["position"][:2], center)]
    axis = max(range(2), key=lambda index: abs(displacement[index]))
    margin = max(0., half[axis] - .065)
    center[axis] += math.copysign(margin, displacement[axis])
    return region_slot(site, center, half_xy=[.065, .065])


def _placed_sites_for_history(spec, scene_name, room, sites, choice, models, rng):
    counts = [count for count in spec["inventory_sizes"] if count <= len(choice["sources"])]
    count = counts[int(rng.integers(len(counts)))]
    requested = _select_groups(choice["sources"], count, rng)
    destination = sites[choice["destination"]]
    first = sites[requested[0]]
    first_approach = sites[first["approach_site_id"]]
    start = _facing_pose(first_approach, _front_inspection_slot(first, first_approach)["center"])
    slots = {"delivery": region_slot(destination, half_xy=[.115, .115])}
    start_room = first["room"]
    work = Workspace(scene_name, start_room, first["parent"], start, slots, 0, models, rng)
    names, categories, approaches, poses, regions = [], {}, {}, {}, {}
    categories_available = list(map(str, rng.permutation(["apple", "lemon", "pear"])))
    for index, site_id in enumerate(requested, start=1):
        site = sites[site_id]
        name, region = f"survey_item_{index:02d}", f"survey_{index:02d}"
        approach = sites[site["approach_site_id"]]
        slot = _front_inspection_slot(site, approach)
        work.region(region, slot)
        category = categories_available[(index - 1) % len(categories_available)]
        work.item(name, category, ITEM_SIZE, region)
        names.append(name)
        categories[name] = category
        approaches[name] = approach["position"][:2]
        poses[name] = _facing_pose(approach, slot["center"])
        regions[name] = region
    minimum, maximum = spec["request_total_range"]
    params = {**work.data, "prototype": "HISTORY_COLLECTION", "contract": {}, "target_keys": names,
              "rooms": list(dict.fromkeys([room, *[sites[key]["room"] for key in requested]])),
              "target_categories": categories, "target_regions": regions,
              "target_approaches": approaches, "view_poses": poses,
              "query_min_total": minimum, "query_max_total": maximum,
              "followup_seed": int(rng.integers(2**31)), "require_history_subset": True,
              "destination_key": "delivery", "destination_label": "DELIVERY",
              "release_stability_steps": 15, "maximum_release_speed_m_s": .02,
              "maximum_release_angular_speed_rad_s": .1}
    objective = (f"Visit the {count} numbered survey areas and inspect the items one area at a time without moving any. "
                 "Keep track of the order in which you first inspect items of the same kind. "
                 "Complete the survey to receive a collection request, then retrieve the requested items in accordance "
                 "with that history and place them in DELIVERY.")
    return params, objective, start_room, "history_multi_retrieval_v1"


def _comparison_workspace(scene_name, room, sites, choice, models, rng):
    support = sites[choice["supply"]]
    if choice.get("comparison_style") == "tabletop":
        axis = int(world_half_xy(support)[1] > world_half_xy(support)[0])
        approach = sites[support["approach_site_id"]]
        start = start_pose(approach)
        facing_delta = approach["position"][1 - axis] - support["position"][1 - axis]
        front = 1 if facing_delta > 0 else -1
        origin = support["position"][:2]

        def regional_slot(along, depth, width, span):
            xy = [o + delta for o, delta in zip(origin, _axis_offset(axis, along, depth * front))]
            return region_slot(support, xy, _axis_offset(axis, width / 2, span / 2))

        slots = {"spares": regional_slot(-.15, -.12, .22, .16),
                 "removed": regional_slot(.15, -.12, .22, .16)}
        plan = {}
        for name, along in zip(COMPARE_REGIONS, (-.216, 0., .216)):
            plan[name] = regional_slot(along, .10, .204, .192)
            slots[name] = {**regional_slot(along, .10, .11, .11), "support": "comparison_" + name}
        work = Workspace(scene_name, room, support["parent"], start, slots, axis, models, rng)
        model = work.pick(_comparison_tray_models(models))
        for name, placement in plan.items():
            raw_slot = len(work.data["placement_slots"])
            work.data["placement_slots"].append(placement)
            work.data["objects"].append(_asset(
                work.models, "tray", rng, "comparison_" + name, TRAY_ENVELOPE, model=model, slot=raw_slot
            ))
        poses = {name: _facing_pose(approach, slots[name]["center"]) for name in COMPARE_REGIONS}
        return work, poses, plan

    boxes = [sites[key] for key in _select_groups(choice["compartments"], len(COMPARE_REGIONS), rng)]
    start = start_pose(sites[boxes[0]["approach_site_id"]])
    axis = int(world_half_xy(support)[1] > world_half_xy(support)[0])
    slots = {}
    for name, offset, width in (("spares", -.08, .25), ("removed", .14, .16)):
        xy = [coordinate + delta for coordinate, delta in zip(support["position"], _axis_offset(axis, offset))]
        slots[name] = region_slot(support, xy, _axis_offset(axis, width / 2, .113))
    for name, box in zip(COMPARE_REGIONS, boxes):
        slots[name] = region_slot(box, half_xy=[.054, .054])
    work = Workspace(scene_name, room, support["parent"], start, slots, axis, models, rng)
    poses = {name: start_pose(sites[box["approach_site_id"]]) for name, box in zip(COMPARE_REGIONS, boxes)}
    return work, poses, {}


def _comparison_sites(scene_name, room, sites, choice, models, rng):
    work, poses, plan = _comparison_workspace(scene_name, room, sites, choice, models, rng)
    originals = list(map(str, rng.permutation(["apple", "lemon", "pear"])))
    original = work.item("original_a", originals[0], ITEM_SIZE, "box_a")
    work.item("original_b", originals[1], ITEM_SIZE, "box_b")
    work.item("spare_a", originals[0], ITEM_SIZE, "spares", model=original["model"])
    newcomer = work.item("new_item", originals[2], ITEM_SIZE, "spares")
    newcomer["slot"] = len(work.data["placement_slots"])
    work.data["placement_slots"].append({"center": [1000., 1000., .2], "half_xy": [.1, .1],
                                  "support": work.data["fixture"], "offstage": True})
    branch = choice["branch"].removeprefix("change_")
    event, recovery = TRANSFER_EVENTS[branch]
    params = {**work.data, "prototype": "TEMPORAL_CHANGE", "contract": {"protected": []},
              "temporal_episode": True, "temporal_branch": branch, "event": event, "recovery": recovery,
              "box_regions": list(COMPARE_REGIONS), "initial_box_items": {"box_a": "original_a", "box_b": "original_b",
                                                                          "box_c": None},
              "view_poses": poses, "comparison_trays": plan,
              "offstage_items": ["new_item"]}
    objective = (
        "Survey BOX A, BOX B and BOX C without moving their contents. Complete Phase 1 after inspecting all "
        "three boxes. During the boundary, the scene may change while you are looking away. "
        "In Phase 2, compare the contents and report no change, added, removed, moved, replaced, or multiple. "
        "Return any displaced item to its original box. Put unexpected arrivals in REMOVED. "
        "Use the matching item in SPARES to replenish a missing original. If nothing changed, leave all items in place."
    )
    return params, objective, room, "compare_change_and_restore_or_collect"


def build(spec, scene_name, rooms, choice, models, rng, alias):
    """Generate a native survey scene and the delayed rule or external event."""
    room = choice["room"]
    collection = spec["recipe"] == "history_collection"
    sites = _room_sites(rooms, room, connected=collection)
    if collection:
        params, objective, source_room, operation = _placed_sites_for_history(spec, scene_name, room, sites, choice, models, rng)
    else:
        params, objective, source_room, operation = _comparison_sites(scene_name, room, sites, choice, models, rng)
    bindings = {item["name"]: {key: item[key] for key in ("name", "category", "model")} for item in params["objects"]}
    defaults = {"survey_budget_fraction": .5} if collection else None
    success = ("Collect the requested first-inspected objects and preserve all other survey items."
               if collection else "Identify the observed change and restore the original box contents.")
    # Survey objects must keep their labelled interior placement after initialization.
    scene_spec = {**spec, "release_support_edges": False} if collection else spec
    base = make_base(scene_spec, scene_name, source_room, alias, params["robot_start"], objective=objective, success=success,
                     bindings=bindings, module=ADAPTER, operation=operation, parameters=params,
                     defaults=defaults)
    return base, params, None
