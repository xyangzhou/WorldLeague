"""Compare declared task alternatives at construction. Used by worldleague template-prepare."""

from collections import defaultdict
from functools import lru_cache
import json
import re

from .templates import fixed_source


# The three columns describe the actual actions, evidence, and success rule.
MECHANISMS = {
    "direct_adjacency": ("visit both rooms and report", "observed door or passage", "answer direct adjacency"),
    "joint_adjacencies": ("explore building and report room pairs", "observed room connections", "answer all adjacency questions"),
    "ordered_pickup": ("visit and pick in order then place on tray", "room and target at each stop", "ordered pickups with complete steady tray"),
    "category_collection": ("search rooms and place on tray", "visible category in specified rooms", "collect every category member"),
    "nearest_anchor": ("inspect anchor and report room", "anchor relative to room boundaries", "identify nearest room"),
    "shared_anchor_room": ("inspect both anchors and report", "two anchor room locations", "answer whether same room"),
    "anchor_room": ("inspect anchor and report room", "anchor relative to room boundaries", "identify containing room"),
    "uncover_one": ("sweep cover then grasp exposed object", "identity after uncovering", "expose in place then retrieve"),
    "uncover_select": ("sweep cover then select and deliver", "identity of exposed alternatives", "deliver designated item and preserve counterpart"),
    "mark_accept": ("turn package then deliver", "underside mark after turning", "deliver accepted item and preserve spare"),
    "mark_replace": ("turn package then quarantine and replace", "underside mark after turning", "quarantine defective item and deliver compatible spare"),
    "resident_delivery": ("open storage and deliver to selected unit", "resident contents after opening", "deliver to unit containing eligible stock"),
    "drawer_mark_match": ("open drawer then match and deliver one", "compare revealed item marks with visible bin sample", "deliver matching item and leave counterpart in storage"),
    "verify_inside": ("inspect contained object", "initial containment", "preserve and verify inside"),
    "place_inside": ("insert then release", "container opening and outside object", "release stably inside"),
    "best_fit": ("compare containers and insert", "object sizes relative to available containers", "verify best fitting assignment"),
    "best_fit_shared": ("compare and sequentially insert", "object sizes relative to available containers", "verify assignments allowing shared container reuse"),
    "tip_into_low_cubby": ("tip and pass through front opening", "height clearance relative to opening", "release completely inside after passing opening"),
    "turn_edge_on_into_rack": ("turn edge on and pass through front opening", "width clearance relative to opening", "release completely inside after passing opening"),
    "length_ranking": ("compare then place by size rank", "intrinsic lengths", "sort into compartments by length"),
    "height_ranking": ("compare then place by size rank", "intrinsic heights", "sort upright into compartments by height"),
    "ordered_stack": ("pick and stack in support order", "support faces and stack roles", "stable stack in prescribed order"),
    "free_stack": ("retrieve and stack", "support faces of tower members", "any upright stable tower"),
    "deliver_fastest_successful_trial": ("release controlled trials then send matching spare down ramp", "arrival times and settled retention after release", "deliver a fastest successful type including ties"),
    "sort_by_trial_retention": ("release controlled trials then group all spares", "observed settled retention of each trial", "place every spare in its retention destination"),
    "history_pickup": ("survey items then collect requested items", "order of actual inspections before request", "earliest inspected identities by requested category and count"),
    "cleaning_use": ("watch cleaning then sort both tools", "visible use of one matching tool", "place used and unused tools in designated areas"),
    "first_handled": ("watch two events then deliver one tool", "visible order of two tools returned to origin", "deliver first handled and leave counterpart in place"),
    "last_handled": ("watch two events then deliver one tool", "visible order of two tools returned to origin", "deliver last handled and leave counterpart in place"),
    "restore_returned": ("clear then deliver then restore obstruction", "obstruction returns after delivery", "restore clear workspace after disturbance"),
    "restore_clear": ("clear then deliver and inspect", "workspace stays clear after delivery", "leave cleared workspace after inspection"),
    "exposed_refill": ("inspect remaining stock and transfer deficit", "exposed count after external removal", "minimum stock with only necessary additions"),
    "closed_refill": ("open storage then count and transfer deficit", "remaining stock revealed after opening following removal", "minimum stock with only necessary additions"),
    "minimal_relocation": ("move blocking items and place payload", "blocker overlap and usable footprint", "clear footprint moving minimum blockers"),
    "primary_available": ("inspect primary then deliver there", "observed free primary region", "deliver to free primary"),
    "use_fallback": ("inspect primary then deliver to fallback", "observed occupied primary region", "use fallback and preserve resident"),
    "sealed_orders": ("read units and allocate sealed packages", "visible quantities on packages", "fulfil disjoint exact orders without splitting"),
    "exclusive_stations": ("schedule and move jobs across stations", "station availability and processing durations", "finish compatible jobs with exclusive stations"),
}

ROOMS = {"conference_hall": "meeting_room", "conference_room": "meeting_room",
         "copy_room": "copy_room", "private_office": "office", "shared_office": "office",
         "pantry_room": "storage_room", "lounge": "living_room", "corridor": "hallway"}
SURFACES = (("shelf", "shelf"), ("rack", "shelf"), ("counter", "counter"), ("cabinet", "cabinet"),
            ("fridge", "refrigerator"), ("refrigerator", "refrigerator"),
            ("desk", "desk"), ("cubicle", "desk"), ("stove", "appliance"), ("chandelier", "ceiling fixture"),
            ("nightstand", "side table"), ("side_table", "side table"), ("coffee_table", "low table"),
            ("table", "table"), ("chair", "chair"), ("bin", "bin"), ("tray", "tray"), ("floor", "floor"))


def room_function(name):
    room = re.sub(r"_\d+$", "", name or "workspace")
    return ROOMS.get(room, room)


def surface(name):
    name = str(name or "").lower()
    return next((kind for fragment, kind in SURFACES if fragment in name),
                re.sub(r"_[a-z]{6}_\d+$", "", name))


def axes(layout, mechanism):
    if mechanism.startswith("tray_"):
        components = ("retrieve and arrange on tray", "relative object positions on tray", mechanism[5:] + " tray arrangement")
    elif mechanism.startswith("mirror_"):
        mode, response = mechanism.removeprefix("mirror_").split("/", 1)
        components = ("inspect cue then " + ("deliver" if response.startswith("deliver") else "rearrange"),
                      mode + " initial camera cue", response)
    elif mechanism.startswith("change_"):
        event = mechanism.removeprefix("change_")
        meaning = {"no_change": ("inspect and report", "leave comparison sites unchanged"),
                   "added": ("remove added object", "remove addition"),
                   "removed": ("retrieve matching spare and replenish", "replace removed identity at original site"),
                   "moved": ("return displaced object", "restore moved identity to its original site"),
                   "replaced": ("remove replacement and replenish", "restore original contents"),
                   "multiple": ("restore multiple changed sites", "restore all affected contents")}
        actions, goal = meaning[event]
        components = ("compare phases then " + actions, "before and after comparison-site contents", goal)
    else:
        components = MECHANISMS[mechanism]
    return dict(layout=layout, actions=components[0], observations=components[1], requirements=components[2])


def mechanisms(task, parent):
    ev = task["private"]["evaluation"]
    op, p = ev["operation"], ev["parameters"]
    c = p.get("contract", {})
    if op == "answer_observed_anchor_region_relation":
        return [{"object_closer_region": "nearest_anchor", "objects_same_region": "shared_anchor_room",
                 "object_in_region": "anchor_room"}[p["source_task_type"]]]
    if op == "H1":
        return ["mark_accept", "mark_replace"]
    if op == "H2":
        return ["restore_returned", "restore_clear"]
    if op == "H5":
        return ["primary_available", "use_fallback"]
    if op == "D2_DRAWER_MATCH" or p.get("prototype") == "D2_DRAWER_MATCH":
        return ["drawer_mark_match"]
    if c.get("tool_order"):
        return ["first_handled", "last_handled"]
    if op == "H3":
        return ["closed_refill" if c.get("stock_visibility") == "closed" else "exposed_refill"]
    if op == "controlled_trials_then_spare_delivery" or "candidate_pairs" in p:
        return ["sort_by_trial_retention" if p.get("outcome_destinations") else "deliver_fastest_successful_trial"]
    if op in ("mirror_reconfigure", "mirror_select_deliver", "classify_appearance_deliver"):
        response = (p["relation"] if op == "mirror_reconfigure" else
                    "deliver according to appearance mode" if op == "classify_appearance_deliver" else "deliver indicated real item")
        return ["mirror_" + p["appearance_mode"] + "/" + response]
    if op == "retrieve_arrange_in_tray":
        goal = p["goal_relation"]
        return ["tray_" + (goal.get("shape") or goal["relation"])]
    if op == "compare_change_and_restore_or_collect":
        return ["change_" + p["source_event_recipe"]["branch"]]
    if op == "pick_release_partial_insert":
        shared = len(set(p["expected_containers"].values())) < len(p["expected_containers"])
        return ["best_fit_shared" if shared else "best_fit"]
    if op == "insert_or_verify_inside":
        return ["verify_inside" if parent == "T52" else "place_inside"]
    if op == "select_pass_aperture":
        return ["tip_into_low_cubby" if parent == "GF2-1" else "turn_edge_on_into_rack"]
    if op == "sort_intrinsic_dimension":
        return ["height_ranking" if parent == "GF3-2" else "length_ranking"]
    return [{"answer_direct_adjacency_with_exploration": "direct_adjacency", "canonical_mapping_joint_world": "joint_adjacencies",
             "visit_rooms_and_collect_on_right_hand_tray": "ordered_pickup", "search_and_collect_on_right_hand_tray": "category_collection",
             "sweep_cloth_retrieve_item": "uncover_one", "uncover_select_and_deliver": "uncover_select",
             "ordered_grasp_lift_stack": "ordered_stack", "build_released_three_object_stack": "free_stack",
             "history_multi_retrieval_v1": "history_pickup", "M1": "cleaning_use", "M3": "resident_delivery",
             "H4": "minimal_relocation", "M2": "sealed_orders", "M4": "exclusive_stations"}[op]]


def linked_edges(rooms, adjacency):
    return [[i, j] for i, a in enumerate(rooms) for j, b in enumerate(rooms[:i]) if b in adjacency.get(a, ())]


def route_layout(stops, edges):
    return "route " + " > ".join(f"{room}/{site}" for room, site in stops) + " passages " + str(edges)


def support_arrangement(role_supports, objects):
    # Equal native names mean colocated roles. Keep that relation and the type, then discard the names.
    roles_by_site = defaultdict(list)
    for role, support in role_supports.items():
        roles_by_site[support].append(role)
    return " | ".join(sorted(surface(objects.get(site, {}).get("category") or site) + "(" +
                             ",".join(sorted(roles)) + ")" for site, roles in roles_by_site.items()))


def task_workspace(task, raw, parent, *, anchor=None, searches=None, measured=None, scene=None):
    ev, bindings = task["private"]["evaluation"], task["private"]["bindings"]
    p = ev["parameters"]
    op = ev["operation"]
    room = room_function(p.get("room") or raw["room"])
    facts = (measured or {}).get("facts", {})
    objects = (measured or {}).get("objects", {})
    if op == "answer_observed_anchor_region_relation":
        keys = p["required_anchor_bindings"]
        regions = anchor["regions"] if anchor else p["target_regions"]
        bound = anchor["bindings"] if anchor else bindings
        return "anchors " + " | ".join(f"{room_function(r)}/{surface(bound[k]['category'])}" for k,r in zip(keys,regions))
    if op == "search_and_collect_on_right_hand_tray":
        layout = p["layout"]
        inventory = layout["added_inventory"] + layout["native_inventory"]
        sites = {(room_function(v["room"]), surface(v["support"])) for v in inventory
                 if v["name"] in p["targets"] and (not searches or v["room"] in searches)}
        return "search " + " | ".join(f"{r}/{s}" for r,s in sorted(sites))
    if op == "answer_direct_adjacency_with_exploration":
        return "connected rooms " + " and ".join(room_function(x) for x in p["required_regions"])
    if op == "canonical_mapping_joint_world":
        return "whole school corridors and classrooms" if parent == "T06" else "whole dwelling and bedrooms"
    if p.get("fixture"):
        if p.get("drawer"):
            sites = {"inspection": p["drawer"]["cabinet"], "destination": p["bin"]["support"]}
        else:
            roles = {"M1": ("delivery",) if p["contract"].get("tool_order") else ("used","clean","cleaning_surface"),
                     "M2": ("stock","order_a","order_b"), "M3": ("unit_a","unit_b"),
                     "M4": ("station_a","station_b","delivery"), "H1": ("delivery","quarantine"),
                     "H2": ("work","delivery","storage"), "H3": ("stock","supply"),
                     "H4": ("target","storage"), "H5": ("primary","fallback")}[op]
            regions = facts.get("candidate_regions", {})
            sites = {role: regions.get(role, {}).get("support") or p["fixture"] for role in roles}
        return room + " / " + support_arrangement(sites, objects)
    if facts.get("stack_supports"):
        supports = facts["stack_supports"]
        sites = {key: supports[row["name"]] for key, row in bindings.items() if row["name"] in supports}
        return room + " / " + support_arrangement(sites, objects)
    if op == "insert_or_verify_inside" and facts.get("support_name"):
        return room + " / container on " + surface(facts["support_name"])
    if op in ("select_pass_aperture", "sort_intrinsic_dimension") and scene:
        variant = next(iter(scene["scene"]["variants"].values()))
        supports = {r["name"]: r["support"] for patch in variant["patches"]
                    for r in patch.get("parameters", {}).get("layout", {}).get("supported_items", [])}
        deck = bindings["deck"]["name"]
        workspace = surface(supports.get(deck, "table"))
        if op == "sort_intrinsic_dimension":
            return room + " / sizing compartments on " + workspace
        pickup = "separate pickup stand" if "pickup_floor" in bindings else "shared work surface"
        return room + " / " + workspace + " / " + pickup + " and front opening"
    if p.get("initial_supports"):
        sites = {role: bindings.get(site, {}).get("name", site) for role,site in p["initial_supports"].items()}
        return room + " / pickups / " + support_arrangement(sites, objects)
    equipment = {"select_pass_aperture":"pickup stand and front opening", "insert_or_verify_inside":"container on supporting surface",
                 "sort_intrinsic_dimension":"size-sorting compartments", "controlled_trials_then_spare_delivery":"ramp, receiver and spare table",
                 "history_multi_retrieval_v1":"inspection shelves and collection bins", "compare_change_and_restore_or_collect":"comparison boxes and spares",
                 "ordered_grasp_lift_stack":"stacking and pickup supports", "build_released_three_object_stack":"stacking and pickup supports",
                 "uncover_select_and_deliver":"covered objects and receiver", "sweep_cloth_retrieve_item":"covered floor site",
                 "mirror_select_deliver":"optical work surface and receiving sites", "mirror_reconfigure":"optical work surface and reference",
                 "classify_appearance_deliver":"optical work surface and receiving sites"}
    return room + " / " + ("ramp, receiver and spare table" if "candidate_pairs" in p else equipment.get(op,op))


@lru_cache(maxsize=4)
def fixed_alternatives(benchmark, fixtures, geometry_path):
    rows = json.loads((benchmark / "catalogue.json").read_text())["tasks"]
    # Native working surfaces and door connections for the fixed suite are reusable
    # when preparing an independent fixture directory on another machine.
    geometry = json.loads(geometry_path.read_text())
    result = []
    for row in rows:
        alias = row["alias"]
        task, scene = fixed_source(benchmark, row, row["variant"])
        raw = json.loads((benchmark / "sources/json_clean" / scene["source"]["json"]).read_text())
        path = fixtures / alias / "observations.json"
        measured = json.loads(path.read_text()) if path.is_file() else geometry.get(alias, {})
        for name in mechanisms(task, alias):
            layout = task_workspace(task, raw, alias, measured=measured, scene=scene)
            extra = {}
            if name == "ordered_pickup":
                p = task["private"]["evaluation"]["parameters"]
                route = p["layout"]["route"]
                items = {v["name"]: v for v in p["layout"]["native_inventory"] + p["layout"]["added_inventory"]}
                stops = [(room_function(r),surface(items[n]["support"])) for r,n in zip(route,p["targets"])]
                edges = None
                if measured:
                    edges = linked_edges(route, measured["room_domains"]["adjacency"])
                layout = route_layout(stops, edges)
                extra = {"stops": stops, "edges": edges}
            result.append(dict(branch=name, axes=axes(layout,name), **extra))
    return result


def group_key(description):
    return tuple(description[k] for k in ("layout", "actions", "observations", "requirements"))


def route_choices(domain, adjacency, fixed):
    name = "ordered_pickup"
    patterns = [row for row in fixed if row["branch"] == name]
    choices = []
    for index, group in enumerate(domain["linked_routes"]):
        rooms = group["rooms"]
        by_room = {}
        for room in rooms:
            sites = defaultdict(list)
            for i, site in enumerate(domain["sites"][room]):
                sites[surface(site["object"]["support"])].append(i)
            by_room[room] = sites
        for count in range(2, len(rooms) + 1):
            relevant = [row for row in patterns if len(row["stops"]) == count and
                        all(any(room_function(room) == function and kind in by_room[room] for room in rooms)
                            for function,kind in row["stops"])]

            def expand(prefix, selected_sites, matched):
                length = len(prefix)
                if length == count:
                    edges = linked_edges(prefix, adjacency)
                    matched = [r for r in matched if r["edges"] is None or r["edges"] == edges]
                    if matched:
                        return
                if not matched or length == count:
                    detail = ", ".join(rooms)
                    layout = f"{count} connected pickup stops from {detail} with ordered prefix {prefix}"
                    selectors = dict(route_group=index, route_length=count, route_prefix=prefix)
                    if selected_sites:
                        selectors["site_indices"] = selected_sites
                    choices.append(dict(name=name, site=group["starts"][0]["room"],
                                        axes=axes(layout,name), selection=selectors))
                    return
                for room in rooms:
                    if room in prefix:
                        continue
                    possible = [r for r in matched if r["stops"][length][0] == room_function(room)]
                    if not possible:
                        expand([*prefix,room], selected_sites, [])
                    else:
                        for kind, indices in by_room[room].items():
                            expand([*prefix,room], {**selected_sites,room:indices},
                                   [r for r in possible if r["stops"][length][1] == kind])

            expand([], {}, relevant)
    return choices
