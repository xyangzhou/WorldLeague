"""Measure memory and constraint mechanisms. Run worldleague template-fixture --help."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

from worldleague.adapters.interactiveworld_candidates import _set
from worldleague.adapters.inventory_candidates import placement_slots
from worldleague.adapters.inventory_memory_history import _inspected_boxes
from worldleague.candidates.high import BOTTOM_TOLERANCE_M, STABLE_SECONDS
from worldleague.candidates.native import CandidateEvaluator


def _pread(session, parameters, evaluator):
    from .fixture_interactions import _head_view

    frame = evaluator.measure()
    reading = _head_view(session, parameters, frame)
    return frame, reading


def _probe_transfer(evaluator, parameters):
    from worldleague.candidates.events import CandidateEvents
    from worldleague.candidates.high import _overlap, _placed

    session = evaluator.session
    contract = parameters["contract"]
    prototype = parameters["prototype"]
    frame, view = _pread(session, parameters, evaluator)
    visible = set(view["visible_names"])
    starts = {part["name"]: next(
        key for key, index in parameters["regions"].items() if index == part["slot"]
    ) for part in parameters["objects"]}
    placements = {name: _placed(frame, name, region) for name, region in starts.items()}
    checks = {"native_starting_placements": all(result is True for result in placements.values())}
    result = {"native_starting_placements": placements, "visible": sorted(visible)}
    events = CandidateEvents(session, parameters)
    if prototype == "H2":
        events._place_in_region(contract["obstruction"], contract["storage"])
        events._place_in_region(contract["payload"], contract["delivery"])
        events.control["h2_phase"] = "pending"
        preview = events.apply_preview("H2", lambda _: None)
        updated, observed = _pread(session, parameters, evaluator)
        destination = contract["work_region"] if contract["disturbance"] else contract["storage"]
        checks.update(post_delivery_event=preview["status"] == "applied",
                      obstruction_on_expected_support=_placed(updated, contract["obstruction"], destination) is True,
                      work_visible="zone_work" in observed["visible_names"])
        result["post_delivery_events"] = preview["events"]
    elif prototype == "H5":
        available = _overlap(frame, contract["resident"], contract["primary"]) is False
        checks.update(primary_matches=available == contract["primary_available"],
                      primary_observed="destination_state" in view["observed_tags"])
        destination = contract["primary"] if available else contract["fallback"]
        events._place_in_region(contract["payload"], destination)
        checks["delivery_supported"] = _placed(evaluator.measure(), contract["payload"], destination) is True
        result["primary_available"] = available
    elif prototype == "H4":
        overlaps = {name: _overlap(frame, name, contract["target_region"]) for name in contract["blockers"]}
        observed = sorted(name for name, overlap in overlaps.items() if overlap is True)
        checks["required_blockers_measured"] = observed == sorted(contract["required_clearance_blockers"])
        result["blocker_overlaps"] = overlaps
    elif prototype == "M2":
        from worldleague.candidates.medium import enumerate_allocations

        labels = session.candidate_initialization_receipt["object_markers"]
        checks.update(quantity_labels_bound=len(labels) == len(contract["units"]),
                      stock_observable=all(name in visible for name in contract["units"]),
                      allocation_exists=bool(enumerate_allocations(contract["units"], contract["orders"])))
    elif prototype == "M4":
        from worldleague.candidates.medium import enumerate_schedules

        support_checks = {}
        for name, job in contract["jobs"].items():
            events._place_in_region(name, job["station"])
            support_checks[name] = _placed(evaluator.measure(), name, job["station"]) is True
            obj = events._owned(name)
            row = frame["objects"][name]
            events._set(obj, row["position"], row["orientation"])
            for _ in range(4):
                events.sim.step()
        schedule = enumerate_schedules(contract["jobs"], contract["handling_s"])
        checks.update(stations_support_assigned_jobs=all(support_checks.values()),
                      schedule_within_deadline=schedule["optimal_makespan_s"] <= contract["deadline_s"])
        result.update(station_support=support_checks, abstract_makespan_s=schedule["optimal_makespan_s"])
    return {**result, "checks": checks, "supported": all(checks.values())}


def _probe_stock_approach(session, parameters, reading):
    from .fixture_tool_stock import terminal_reading

    slot = placement_slots(parameters)[parameters["regions"]["stock"]]
    pose = slot.get("inspection_pose")
    wanted = f"stock_count:{reading['remaining_count']}"
    if not pose or wanted in reading["observed"] or reading.get("opened") is not True:
        return
    prelude = session._candidate_prelude_controller
    _set(session.robot, pose["position"], pose["orientation"])
    for _ in range(5):
        session.pipeline.og.sim.step()
    frame, view = _pread(session, parameters, prelude.evaluator)
    prelude.events.on_observation_delivered(frame, set(view["visible_names"]))
    reading["stock_approach_view"] = {
        "pose": pose, "visible": view["visible_names"], "status": view["status"],
    }
    reading["observed"] = list(session.candidate_state["observed"])
    if wanted in reading["observed"]:
        reading["staged_goal"] = terminal_reading(session, parameters, prelude)


def probe(session, task, choice):
    """Measure the bound world in a named development fixture."""
    parameters = task.definition.private.evaluation.parameters
    prototype = parameters["prototype"]
    if prototype in ("HISTORY_COLLECTION", "TEMPORAL_CHANGE"):
        return history_probe(session, task, choice)
    if prototype in ("M1", "H3"):
        from .fixture_interactions import observe_interaction

        runtime_dir = task.path.parents[2]
        reading = observe_interaction(session, task, runtime_dir)
        contract = parameters["contract"]
        if contract.get("stock_visibility") == "closed":
            _probe_stock_approach(session, parameters, reading)
        tags = set(reading["observed"])
        if contract.get("stock_visibility"):
            count = reading["remaining_count"]
            supported = (reading["initial_count"] == count + 1 and f"stock_count:{count}" in tags
                         and reading.get("staged_goal", {}).get("terminal_result", {}).get("task_success") is True)
            if contract["stock_visibility"] == "closed":
                supported = (supported and reading.get("closed_after_event") is True
                             and reading.get("opened") is True)
                slot = placement_slots(parameters)[parameters["regions"]["stock"]]
                reading["native_opening"] = slot["opening"]
        elif contract.get("tool_order"):
            supported = ({f"handled:{name}" for name in contract["tools"]} <= tags
                         and reading.get("staged_goal", {}).get("terminal_result", {}).get("task_success") is True)
        else:
            supported = f"use:{contract['used_tool']}" in tags
        return {**reading, "supported": supported}
    with TemporaryDirectory(prefix="worldleague-memory-probe-") as output:
        return _probe_transfer(CandidateEvaluator(session, None, {"parameters": parameters}, Path(output)), parameters)


def _capture_at(session, params, evaluator, pose):
    from .fixture_interactions import _head_view

    _set(session.robot, pose["position"], pose["orientation"])
    for _ in range(4):
        session.pipeline.og.sim.step()
    frame = evaluator.measure()
    return frame, _head_view(session, params, frame)


def _survey_supported(item, region):
    lower, upper = region["aabb"]
    lo, hi = item["aabb"]
    return (region["support"] in item["contacts"]
            and abs(lo[2] - lower[2]) <= BOTTOM_TOLERANCE_M
            and all(lower[axis] <= lo[axis] <= hi[axis] <= upper[axis] for axis in range(2)))


def history_probe(session, task, choice):
    """Read native viewpoints and the declared event only in named development worlds."""
    params = task.definition.private.evaluation.parameters
    with TemporaryDirectory(prefix="worldleague-memory-history-") as directory:
        evaluator = CandidateEvaluator(session, None, {"parameters": params}, Path(directory))
        if params["prototype"] == "HISTORY_COLLECTION":
            item_receipts = {}
            for name, pose in params["view_poses"].items():
                frame, reading = _capture_at(session, params, evaluator, pose)
                region = params["target_regions"][name]
                props = frame["objects"][name]
                item_receipts[name] = {"visible": name in reading["visible_names"],
                                       "supported": _survey_supported(props, frame["regions"][region]),
                                       "expected_support": frame["regions"][region]["support"],
                                       "contacts": props["contacts"], "aabb_m": props["aabb"],
                                       "region_aabb_m": frame["regions"][region]["aabb"],
                                       "native_view": reading["status"]}
            return {"supported": all(row["visible"] and row["supported"] for row in item_receipts.values()),
                    "native_survey_views": item_receipts}
        ctrl = session.temporal_phase_controller
        first = ctrl.measure()
        first_coverage = set()
        for pose in params["view_poses"].values():
            _, reading = _capture_at(session, params, evaluator, pose)
            first_coverage.update(_inspected_boxes(params, reading, first["slots"]))
        ctrl.prepared_boundary = (0, 0)
        event = ctrl.advance()
        second_coverage = set()
        for pose in params["view_poses"].values():
            _, reading = _capture_at(session, params, evaluator, pose)
            second_coverage.update(_inspected_boxes(params, reading, event["after"]))
        boxes = set(params["box_regions"])
        sim = session.pipeline.og.sim
        for _ in range(math.ceil(STABLE_SECONDS / sim.get_sim_step_dt())):
            sim.step()
        measured = ctrl.measure()
        settled = measured["slots"] == event["after"]
        frame = measured.get("frame") or evaluator.measure()
        placement = {}
        for region, name in event["after"].items():
            if name is None:
                continue
            item = frame["objects"][name]
            placement[region] = {"object": name, "supports_contacted": item["contacts"], "aabb_m": item["aabb"],
                                 "region_aabb_m": frame["regions"][region]["aabb"],
                                 "linear_speed_m_s": item["linear_speed"],
                                 "angular_speed_rad_s": item["angular_speed"]}
        return {"supported": settled and boxes <= first_coverage and boxes <= second_coverage and event["branch"] == params["temporal_branch"],
                "phase_1_sites_observed": sorted(first_coverage), "phase_2_sites_observed": sorted(second_coverage),
                "native_event": event, "contents_settled": settled, "settled_contents": measured["slots"],
                "settled_placement": placement}
