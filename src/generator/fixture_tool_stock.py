"""Read staged terminal evidence for named D5 tool-order and D6 stock fixtures.

Call terminal_reading from a named template-fixture probe after the observations
have been delivered through the native candidate observation hook.
"""

import math

import numpy as np

from worldleague.candidates import high, medium
from worldleague.candidates.tool_stock import _stock_placement


def _availability(reason, **details):
    return {"status": "availability_only", "reason": reason, **details}


def _stock_cells(events, frame, selected):
    """Project the staged footprints into distinct free cells on the measured support."""
    from worldleague.adapters.active_layout import _support_ray_surface
    from worldleague.adapters.wia_stock import _cell_centers

    contract = events.contract
    region = frame["regions"][contract["stock_region"]]
    bounds = np.asarray(region["aabb"])
    support = events._lookup(region["support"])
    height = region["support_z"]
    records = frame["objects"]
    size = next(spec["size"] for spec in events.parameters["objects"] if spec["name"] == selected[0])
    capacity = max(contract["initial_stock"], contract["target_count"])
    cells = _cell_centers(region, capacity, size)
    occupied = []
    for name, record in records.items():
        box = np.asarray(record["aabb"])
        if name not in selected and box[0, 2] <= height + .10 and box[1, 2] > height + .002:
            occupied.append(box[:, :2])
    placements = []
    for name in selected:
        obj = events._owned(name)
        record = records[name]
        box = np.asarray(record["aabb"])
        for xy in cells:
            shift = xy - box[:, :2].mean(axis=0)
            footprint = box[:, :2] + shift
            if np.any(footprint[0] < bounds[0, :2]) or np.any(footprint[1] > bounds[1, :2]):
                continue
            if any(np.all(np.minimum(footprint[1], other[1] + .01) >
                          np.maximum(footprint[0], other[0] - .01)) for other in occupied):
                continue
            try:
                surface = _support_ray_surface(
                    obj, support, [*xy, height + .04], [*xy, height - .04], "staged_stock_cell",
                )["surface_z_m"]
            except ValueError:
                continue
            offset = np.array([*shift, surface - box[0, 2] + .001])
            position = (np.asarray(record["position"]) + offset).tolist()
            placements.append((obj, position, record["orientation"]))
            occupied.append(footprint)
            break
        else:
            return None
    return placements


def terminal_reading(session, p, prelude):
    """Stage the declared physical goal and reduce its native fixture history."""
    contract = p["contract"]
    if not prelude.delivered:
        return _availability("The named fixture has no delivered candidate history.")
    events = prelude.events
    evaluator = prelude.evaluator
    start = evaluator.measure()
    history = {frame["time_s"]: frame for frame in
               [*evaluator.prelude_frames, *evaluator.frames, start]}
    if contract.get("tool_order"):
        ordered = sorted(
            (event for event in start["events"] if event["type"] == "tool_handled" and event.get("authored")),
            key=lambda event: event["time_s"],
        )
        names = [event["object"] for event in ordered]
        if len(names) != 2 or set(names) != set(contract["tools"]) or any(
            f"handled:{name}" not in start["observed"] for name in names
        ):
            return _availability("The two authored handling events have not both been observed.")
        selected = [names[0 if contract["tool_order"] == "first" else -1]]
        details = {"requested_order": contract["tool_order"], "destination": contract["destination"]}
        events._place_in_region(selected[0], contract["destination"])
        reducer, dwell = medium.evaluate, medium.STABILITY_S
    elif contract.get("stock_visibility"):
        if contract["stock_visibility"] == "closed":
            opened = start["equipment"][contract["compartment"]]["closed"] is False
            if not opened:
                return _availability("The native stock compartment still needs to be opened and observed.")
        stock = [_stock_placement(start, contract, name) for name in contract["stock"]]
        count = stock.count(True)
        if None in stock or f"stock_count:{count}" not in start["observed"]:
            return _availability("The measured revised stock has no complete delivered count.")
        deficit = max(0, contract["target_count"] - count)
        supply = [name for name in contract["supply"]
                  if high._placed(start, name, contract["supply_region"]) is True]
        details = {"observed_stock_count": count, "required_additions": deficit}
        if len(supply) < deficit:
            return _availability("The measured supply does not cover the observed deficit.", **details)
        selected = supply[:deficit]
        placements = _stock_cells(events, start, selected) if selected else []
        if placements is None:
            return _availability("The measured stock footprint has insufficient free supported cells.", **details)
        for obj, position, orientation in placements:
            events._set(obj, position, orientation)
        reducer, dwell = high.evaluate, high.STABLE_SECONDS
    else:
        return _availability("This named mechanism has no staged tool-order or stock readback.")
    sim = session.pipeline.og.sim
    for _ in range(math.ceil((dwell + .5) / sim.get_sim_step_dt())):
        sim.step()
        frame = evaluator.measure()
        history[frame["time_s"]] = frame
    frames = [history[time] for time in sorted(history)]
    result = reducer(p["prototype"], contract, frames[-1], frames[:-1])
    if contract.get("stock_visibility"):
        details["terminal_stock_count"] = result["action_cost"]["current_inventory_count"]
    return {
        "status": "staged_fixture", "selected_names": selected, **details,
        "terminal_result": {"task_success": result["task_success"],
                            "evaluation_validity": result["evaluation_validity"]},
        "native_goal_checks": result["checks"],
    }
