"""Native authored tool-order and revised-stock evidence for candidate tasks.

Run the named development cases with worldleague template-fixture --definition FILE.
"""

import math


def _sample_physics(events):
    events.sim.step()
    sample = getattr(events, "physics_sample_callback", None)
    if callable(sample):
        sample()


def _tool_preview(events, receipt, capture):
    from worldleague.candidates.events import _list

    contract = events.contract
    order = contract["handling_sequence"]
    if len(order) != 2 or set(order) != set(contract["tools"]):
        raise ValueError("Tool handling requires the two declared tools in chronological order.")
    events.state["last_preview_receipt"] = receipt
    events._capture(receipt, capture, "before_tool_handling")
    for index, name in enumerate(order, start=1):
        obj = events._owned(name)
        start, orientation = [_list(value) for value in obj.get_position_orientation()]
        try:
            for step, dz in enumerate((.065, .13, .195, .13, .065, 0.), start=1):
                events._set(obj, [start[0], start[1], start[2] + dz], orientation)
                _sample_physics(events)
                if step == 3:
                    lifted = _list(obj.get_position_orientation()[0])[2] - start[2]
                    if lifted < .15:
                        raise RuntimeError("The authored handling event did not lift the native tool.")
                    receipt["events"].append(events._emit("tool_handled", object=name, lift_m=lifted))
                events._capture(receipt, capture, f"tool_handling_{index}_{step}")
        finally:
            events._set(obj, start, orientation)
        for _ in range(4):
            _sample_physics(events)
        events._capture(receipt, capture, f"tool_return_{index}")
    receipt["events"].append(events._emit("tools_returned", objects=list(contract["tools"])))
    _sample_physics(events)
    events._capture(receipt, capture, "after_both_tool_returns")
    receipt.update(status="applied", authored_intervention=True)
    return receipt


def measure_stock(session, parameters, frame):
    """Add articulated compartment state and native membership to a physics frame."""
    if parameters["contract"]["stock_visibility"] != "closed":
        return
    from omnigibson.object_states import Inside, Open

    lookup = session.env.scene.object_registry
    name = parameters["contract"]["compartment"]
    unit = lookup("name", name)
    frame["equipment"] = {name: {"closed": not bool(unit.states[Open].get_value())}}
    for item, record in frame["objects"].items():
        # Every unit counted in this branch has to rest on the compartment.
        # Native Inside supplies an independent containment check for those units.
        record["inside"] = (
            [name] if name in record["contacts"] and lookup("name", item).states[Inside].get_value(unit) else []
        )


def _stock_placement(frame, contract, name):
    from worldleague.candidates.high import _placed

    placed = _placed(frame, name, contract["stock_region"])
    if placed is not True or contract["stock_visibility"] == "exposed":
        return placed
    inside = frame.get("objects", {}).get(name, {}).get("inside")
    return contract["compartment"] in inside if isinstance(inside, list) else None


def _stock_preview(events, receipt, capture):
    from worldleague.candidates.high import STABLE_SECONDS, _placed, _preserved

    contract = events.contract
    item = contract["removal_item"]
    before = events._measure()
    measure_stock(events.session, events.parameters, before)
    if _stock_placement(before, contract, item) is not True:
        receipt["reason"] = "The authored removal item is not physically stocked."
        return receipt
    if contract["stock_visibility"] == "closed" and not before["equipment"][contract["compartment"]]["closed"]:
        receipt["reason"] = "The stock compartment must start closed."
        return receipt
    events._capture(receipt, capture, "before_external_stock_removal")

    def removed():
        receipt["events"].append(events._emit("external_removal", object=item))

    events._place_in_region(item, contract["removal_region"], on_first_step=removed)
    # The existing terminal dwell also applies when there is no shortage.
    for _ in range(math.ceil(STABLE_SECONDS / events.sim.get_sim_step_dt())):
        _sample_physics(events)
    after = events._measure()
    measure_stock(events.session, events.parameters, after)
    if _placed(after, item, contract["removal_region"]) is not True:
        receipt["reason"] = "The removed unit did not settle at its removal site."
        return receipt
    events._capture(receipt, capture, "after_external_stock_removal")
    remaining = sum(_stock_placement(after, contract, name) is True for name in contract["stock"])
    receipt.update(status="applied", authored_intervention=True, remaining_count=remaining,
                   preservation_valid=_preserved([before, after], [name for name in contract["stock"] if name != item]))
    return receipt


def apply_preview(events, kind, receipt, capture):
    """Return a authored event receipt when the declared mechanism applies."""
    if kind == "M1" and events.contract.get("tool_order"):
        return _tool_preview(events, receipt, capture)
    if kind == "H3" and events.contract.get("stock_visibility"):
        return _stock_preview(events, receipt, capture)
    return None


def observe(events, frame, visible_names):
    """Record new evidence only for the synchronized delivered mounted view."""
    from worldleague.candidates.events import region_visible

    contract = events.contract
    time = frame["time_s"]
    tags = []
    if contract.get("tool_order"):
        for event in frame["events"]:
            if (event["type"] == "tool_handled" and event["time_s"] == time
                    and event["object"] in visible_names):
                tags.append(f"handled:{event['object']}")
    elif contract.get("stock_visibility"):
        revised = any(event["type"] == "external_removal" and event.get("authored")
                      and event["time_s"] <= time for event in frame["events"])
        compartment = frame.get("equipment", {}).get(contract.get("compartment"), {})
        can_see_inside = contract["stock_visibility"] == "exposed" or compartment.get("closed") is False
        if revised:
            placements = {name: _stock_placement(frame, contract, name) for name in contract["stock"]}
            if None in placements.values():
                events.control.pop("stock_observation", None)
            else:
                members = sorted(name for name, placed in placements.items() if placed)
                reading = events.control.get("stock_observation")
                if reading is None or reading["members"] != members:
                    reading = {"members": members, "seen": []}
                    events.control["stock_observation"] = reading
                if can_see_inside:
                    stocked = set(members)
                    seen = set(reading["seen"]) | (stocked & visible_names)
                    reading["seen"] = sorted(seen)
                    complete_view = stocked <= seen if stocked else region_visible(
                        visible_names, contract["stock_region"])
                    if complete_view:
                        tags.append(f"stock_count:{len(stocked)}")
    return [tag for candidate in tags if (tag := events._observe(candidate))]


def score_tool_order(contract, frames, checks, evidence):
    """Resolve first or last from observed ordered events, then check the one-item goal."""
    from worldleague.candidates.high import _events
    from worldleague.candidates.medium import _and, _identity, _observed, _placement, _protected, _stable

    tools = contract["tools"]
    ordered = sorted((event for event in _events(frames, "tool_handled") if event.get("authored") is True),
                     key=lambda event: event["time_s"])
    returned = _events(frames, "tools_returned")
    complete = (
        len(ordered) == 2 and {event["object"] for event in ordered} == set(tools)
        and len(returned) == 1 and returned[0].get("authored") is True
        and ordered[0]["time_s"] < ordered[1]["time_s"] < returned[0]["time_s"]
    )
    checks.add("ordered_tool_events", complete)
    if not complete:
        return
    for event in ordered:
        name = event["object"]
        checks.add(f"observed_handling:{name}", _observed(frames, f"handled:{name}", after=event["time_s"]))
    checks.add("identity_continuity", _identity(frames, tools))
    restored = [frame for frame in frames if frame["time_s"] >= returned[0]["time_s"]]
    baseline = frames[0]
    start = restored[0]
    checks.add("both_returned_to_start", _protected([baseline, start], tools))
    selected = ordered[0 if contract["tool_order"] == "first" else -1]["object"]
    counterpart = next(name for name in tools if name != selected)
    destination = contract["destination"]
    checks.add("selected_placement", _stable(restored, selected, destination))
    other_at_destination = _placement(frames[-1], counterpart, destination)
    at_start = _protected([baseline, *restored], [counterpart])
    final = frames[-1]["objects"][counterpart]
    starting_contacts = set(baseline["objects"][counterpart]["contacts"])
    still_supported = bool(starting_contacts.intersection(final["contacts"]))
    checks.add("counterpart_left_at_start", _and([at_start, final["held"] is False, still_supported]))
    checks.add("one_tool_delivered", None if other_at_destination is None else not other_at_destination)
    evidence.update(handling_order=[event["object"] for event in ordered], selected_tool=selected,
                    counterpart=counterpart, return_time_s=returned[0]["time_s"])


def score_stock_count(contract, frames, checks, cost):
    """Derive the refill deficit from the measured, delivered post-removal count."""
    from worldleague.candidates.high import _all, _events, _first_stable_time, _placed, _preserved, _stable

    region, supply = contract["stock_region"], contract["supply_region"]
    names = contract["stock"]
    target = contract["target_count"]
    initial = {name: _stock_placement(frames[0], contract, name) for name in names}
    current = {name: _all([_stable(frames, name, region), _stock_placement(frames[-1], contract, name)])
               for name in names}
    checks["inventory_measurements"] = None if None in initial.values() or None in current.values() else True
    cost.update(initial_inventory_count=sum(value is True for value in initial.values()),
                current_inventory_count=sum(value is True for value in current.values()))
    removed = _events(frames, "external_removal")
    revision = removed[0] if len(removed) == 1 else {}
    item = revision.get("object")
    remaining = [name for name in names if initial[name] is True and name != item]
    later = [frame for frame in frames if frame["time_s"] >= revision.get("time_s", float("inf"))]
    revised = (revision.get("authored") is True and item == contract["removal_item"]
               and initial[item] is True and bool(later)
               and _stock_placement(later[0], contract, item) is False)
    checks["revision_event_occurred"] = revised
    if not revised:
        return
    deficit = max(0, target - len(remaining))
    observed = next((frame for frame in later if f"stock_count:{len(remaining)}" in frame["observed"]
                     and all(_stock_placement(frame, contract, name) is True for name in remaining)), None)
    checks["observed_revised_stock"] = observed is not None
    potential = [name for name in names if initial[name] is False]
    additions = {name: time for name in [*potential, item]
                 if (time := _first_stable_time(later, name, region)) is not None}
    checks["stock_seen_before_adding"] = not additions or (
        observed is not None and observed["time_s"] < min(additions.values()))
    allowed_source = {name for name in potential if _placed(frames[0], name, supply) is True}
    checks["only_supply_transferred"] = set(additions) <= allowed_source
    checks["no_unnecessary_additions"] = len(additions) <= deficit
    checks["minimum_inventory"] = cost["current_inventory_count"] >= target
    checks["initial_inventory_retained"] = _all([
        _preserved([frames[0], *later], remaining), *(current[name] for name in remaining)])
    checks["protected_preserved"] = _preserved(frames, contract.get("protected", []))
    if not deficit:
        checks["untouched_supply"] = _preserved(frames, list(allowed_source))
    cost.update(remaining_stock_count=len(remaining), observed_stock_count=len(remaining) if observed else None,
                allowed_additions=deficit, completed_additions=len(additions),
                unnecessary_additions=max(0, len(additions) - deficit))


def score_relocation_requirement(contract, frames, checks, cost):
    """Check the minimum set of relocations for the marked clearance area."""
    from worldleague.candidates.high import _all, _moved, _overlap

    target = contract["target_region"]
    overlaps = {name: _overlap(frames[0], name, target) for name in contract["blockers"]}
    count = None if None in overlaps.values() else sum(overlaps.values())
    expected = contract["required_clearance_relocations"]
    cost["minimum_relocations"] = count
    checks["starting_clearance_matches_requirement"] = None if count is None else count == expected
    comparisons = []
    for name, required in overlaps.items():
        moved = _moved(frames, name)
        comparisons.append(None if required is None or moved is None else moved == required)
    checks["only_necessary_blockers_relocated"] = _all(comparisons)
