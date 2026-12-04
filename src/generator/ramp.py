"""Construct inventory-bound native ramp experiments. Use template-prepare --template d4-compare-ramp-trials."""

from math import cos, pi, sin
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from .benchmark_choices import room_function
from .scene_workspace import make_base, start_pose, world_half_xy


BRANCHES = {"d4-compare-ramp-trials": ("deliver_fastest_successful_trial", "sort_by_trial_retention")}
MODULE = "worldleague.adapters.inventory_ramp"
LAYOUT = "worldleague.adapters.active_layout"
RAMP_SIZE = [.59, .19, .016]
ROUND = ("pool_ball", "tennis_ball", "orange", "baseball")
OTHER = ("match_box", "bar_soap", "eraser", "apple", "lemon", "tangerine")
SLOPES_DEG = {"moderate": (13., 19.), "gentle": (6., 9.), "shallow": (4., 5.6)}
COLOR = {"ramp": (.49, .43, .36), "receiver": (.12, .38, .79), "trial_mat": (.97, .79, .15),
         "spare_mat": (.18, .70, .31), "retained": (.58, .27, .74), "not_retained": (.92, .42, .11)}


def choices(spec, scene_name, rooms, models):
    for room, record in rooms.items():
        sites = {s["id"]: s for s in record["sites"]}
        for site in sites.values():
            if site["kind"] != "surface" or not site.get("approach_site_id"):
                continue
            half = world_half_xy(site)
            # The stock mats, ramp and receiver occupy a 1.10 m by 0.76 m patch.
            if max(half) < .55 or min(half) < .38 or not .32 <= site["position"][2] <= .99:
                continue
            if site.get("headroom_m") is not None and site["headroom_m"] < .27:
                continue
            approach = sites[site["approach_site_id"]]
            preference = (int("table" in site["category"]) * 2 +
                          min(.8, approach["clearance_m"]) + min(.8, min(half)))
            for branch in BRANCHES["d4-compare-ramp-trials"]:
                profiles = [("smooth", "moderate", ""), ("textured", "moderate", "-textured"),
                            ("smooth", "gentle", "-gentle")]
                if branch == "sort_by_trial_retention":
                    profiles.append(("smooth", "shallow", "-shallow"))
                for finish, slope, suffix in profiles:
                    yield {"branch": branch, "finish": finish, "slope": slope, "calibration": branch + suffix,
                           "site": site["id"], "room": room, "fixture_preference": preference,
                           "workspace": room_function(room) + " / ramp, receiver and spare table"}


def build(spec, scene_name, rooms, choice, models, rng, alias):
    room = choice["room"]
    sites = {s["id"]: s for s in rooms[room]["sites"]}
    site = sites[choice["site"]]
    approach = sites[site["approach_site_id"]]
    start = start_pose(approach)
    start["position"][2] += .025
    half = world_half_xy(site)
    heading = 0. if half[0] >= half[1] else pi / 2
    yaw = Rotation.from_rotvec([0., 0., heading])
    origin = np.asarray(site["position"])
    sort = choice["branch"] == BRANCHES["d4-compare-ramp-trials"][1]
    # Geometry is expressed in metres in the patch frame.
    def world(x, y, z):
        return (origin + yaw.apply([x, y, z])).tolist()

    objects, supports, pairs = [], [], []
    bindings = {"candidate_table": {"name": site["parent"], "category": site["category"], "model": site["model"]}}
    def block(name, center, size, color, pitch=0., visible_only=False):
        rotation = yaw * Rotation.from_rotvec([0., pitch, 0.])
        objects.append({"name": name, "type": "PrimitiveObject", "category": "object", "primitive_type": "Cube",
                        "position": world(*center), "orientation": rotation.as_quat().tolist(), "size": 1.,
                        "scale": list(size), "fixed_base": True, "visual_only": visible_only, "rgba": [*color, 1.]})
        bindings[name] = {"name": name, "category": "object"}

    pitch_range = SLOPES_DEG[choice.get("slope", "moderate")]
    pitch = float(np.deg2rad(rng.uniform(*pitch_range)))
    # A single material quantile also lets a named fixture vary only the finish.
    sampled_finish = ("textured", "smooth")[int(rng.integers(2))]
    low_friction = choice.get("finish", sampled_finish) == "smooth"
    static = float(rng.uniform(.035, .08) if low_friction else rng.uniform(.32, .45))
    material = {"static_friction": static, "dynamic_friction": static * .75, "restitution": .03}
    release_x = -.19 + float(rng.uniform(*spec["release_shift_m"]))
    ramp_center = np.array([-.185, -.175, .022 + RAMP_SIZE[0] / 2 * sin(pitch)])
    tilt = Rotation.from_rotvec([0., pitch, 0.])
    block("ramp", ramp_center, RAMP_SIZE, COLOR["ramp"], pitch)
    block("release_marker", ramp_center + tilt.apply([release_x, 0., .009]), [.018, .176, .001],
          (.96, .14, .11), pitch, True)
    end_x = ramp_center[0] + RAMP_SIZE[0] / 2 * cos(pitch)
    block("receiver", [end_x + .191, -.175, .018], [.40, .29, .012], COLOR["receiver"])
    for name, x, y, shape in (
        ("end_wall", end_x + .387, -.175, [.014, .31, .12]),
        ("side_a", end_x + .195, -.326, [.40, .012, .10]),
        ("side_b", end_x + .195, -.024, [.40, .012, .10]),
    ):
        block(name, [x, y, .070], shape, COLOR["receiver"])
    for name, y in (("trial_mat", .074), ("spare_mat", .245)):
        block(name, [-.22, y, .011], [.53, .137, .008], COLOR[name])
    if sort:
        for name, x in (("retained", .152), ("not_retained", .405)):
            block(name, [x, .178, .014], [.24, .28, .012], COLOR[name])
    apparatus = list(bindings)
    # One rolling type, one disk or package, and a third different native type.
    families = [c for c in ROUND if c in models]
    other = [c for c in OTHER if c in models]
    first = str(rng.choice(families))
    second = str(rng.choice(other))
    third = str(rng.choice([c for c in families + other if c not in (first, second)]))
    chosen = [first, second, third]
    columns = rng.permutation([-.385, -.22, -.055])
    free_orientations, positions = [], {}
    for i, (category, x) in enumerate(zip(chosen, columns)):
        pool = models[category]
        model = pool[int(rng.integers(len(pool)))]
        dims = np.asarray(model["dimensions_m"])
        size = dims * (float(rng.uniform(.046, .062)) / dims.max())
        pair = {"label": category.replace("_", " "), "trial": f"trial_{i}", "spare": f"spare_{i}"}
        pairs.append(pair)
        projection = np.array([size[0] * cos(pitch) + size[2] * sin(pitch), size[1]]) / 2
        if np.any(projection + [abs(release_x), 0.] >= np.asarray(RAMP_SIZE[:2]) / 2):
            return None, {}, "release_on_ramp"
        for role, y in (("trial", .074), ("spare", .245)):
            key, mat = pair[role], role + "_mat"
            if abs(x + .22) + size[0] / 2 + spec["mat_edge_margin_m"] > .265 or size[1] / 2 + spec["mat_edge_margin_m"] > .0685:
                return None, {}, "trial_support_footprint"
            position = world(x, y, .015 + size[2] / 2 + .009)
            positions[key] = position[:2]
            bindings[key] = {"name": key, "category": category, "model": model["model"]}
            supports.append({"name": key, "support": mat})
            objects.append({**bindings[key], "type": "DatasetObject", "bounding_box": size.tolist(),
                            "fixed_base": False, "visual_only": False, "position": position,
                            "orientation": yaw.as_quat().tolist()})
            if category in ROUND:
                free_orientations.append(key)
    target = ("Place each spare on the labelled RETAINED or NOT RETAINED tray according to its matching trial."
              if sort else "Send a matching spare down the ramp for the fastest trial that stayed in the receiver. "
              "Either type within 0.15 seconds of the fastest qualifying time is acceptable.")
    objective = ("Test each of the three types from the yellow mat at the red mark without pushing. Release each in "
                 "its initial resting orientation, observe it for three seconds, and clear the ramp between trials. "
                 "Finish all trials before picking up a spare from the green mat. " + target)
    params = {"candidate_pairs": pairs, "ramp_dimensions_m": RAMP_SIZE, "release_local_x_m": release_x,
              "trial_duration_s": 3., "arrival_tie_tolerance_s": .15, "orientation_free_keys": free_orientations,
              "apparatus_keys": apparatus, "trial_support_keys": ["ramp", "receiver", "end_wall", "side_a", "side_b", "candidate_table"],
              **material}
    layout = {"scene_model": scene_name, "rooms": [room], "robot_start": start, "objects": objects,
              "supported_items": supports, "friction": {"ramp": material},
              "synchronize_authored_poses_before_alignment": True}
    setup = {"revision": "inventory_ramp", "layout": layout}
    patches = [{"operation": "category_initialization", "phase": phase, "module": LAYOUT, "parameters": setup}
               for phase in ("before_construction", "after_postprocessing")]
    if sort:
        params["outcome_destinations"] = {"retained": "retained", "not_retained": "not_retained"}
        patches.append({"operation": "category_initialization", "phase": "after_postprocessing", "module": MODULE,
                        "parameters": {"destination_labels": {"retained": "RETAINED", "not_retained": "NOT RETAINED"}}})
    base = make_base(spec, scene_name, room, alias, start, objective=objective, success=target + " Leave the spare or spares released and still.",
                     module=MODULE, operation="controlled_trials_then_spare_sort" if sort else "controlled_trials_then_spare_delivery",
                     parameters=params, bindings=bindings, patches=patches, defaults={"max_steps": 240})
    realized_pairs = [{**p, "trial_name": p["trial"], "spare_name": p["spare"]} for p in pairs]
    goal = {"kind": "sort_by_trial_retention" if sort else "fastest_successful_observed_trial",
            "trial_to_spare": {p["trial"]: p["spare"] for p in pairs}, "records_path": ["trial_records"]}
    if sort:
        goal["destinations"] = params["outcome_destinations"]
    return base, {"ramp": "ramp", "receiver": "receiver", "release_marker": "release_marker", "pairs": realized_pairs,
                  "goal": goal, "stock_xy_m": positions, "trial_duration_s": 3., "ramp_material": material,
                  "inclination_rad": pitch, "release_local_x_m": release_x, "site": site["id"]}, None


def example(spec, choice, realized):
    actions = []
    for pair in realized['pairs']:
        trial = pair['trial_name']
        actions.extend([{'action': 'pick_and_release_at_mark', 'object': trial, 'ramp': realized['ramp'],
                         'release_marker': realized['release_marker'], 'use_initial_resting_orientation': True},
                        {'action': 'observe_trial', 'object': trial, 'duration_s': realized['trial_duration_s']},
                        {'action': 'return_trial_to_mat', 'object': trial,
                         'position_xy_m': realized['stock_xy_m'][trial]}])
    if realized['goal']['kind'] == 'sort_by_trial_retention':
        actions.append({'action': 'sort_matching_spares_by_trial_outcome', 'selector': realized['goal']})
    else:
        actions.extend([{'action': 'select_unused_spare', 'selector': realized['goal']},
                        {'action': 'release_selected_spare_at_mark', 'ramp': realized['ramp'],
                         'release_marker': realized['release_marker'], 'receiver': realized['receiver']}])
    return [*actions, {'action': 'done'}]


def probe(session, task, choice):
    from .fixture_ramp import measure_ramp
    with TemporaryDirectory(prefix="wl-ramp-fixture-") as tmp:
        reading = measure_ramp(session, task, tmp)
    application = reading["application"]
    ok = bool(application.get("qualified_by_delivery_rule") or application.get("condition_met"))
    return {"supported": ok, "reason": None if ok else application.get("reason", "Spare delivery or sorting did not settle."),
            "trial_records": reading["trial_records"], "ranking": reading["retained_arrival_ranking"],
            "material": reading["native_ramp_material"], "application": application}
