"""Bind illustrative memory-task actions after acceptance.

Run through `worldleague generate --template TEMPLATE`.
"""

from common.planning import enumerate_allocations, enumerate_schedules


def _place(name, region):
    return {"action": "place_and_release", "object": name, "region": region}


def example(spec, choice, params):
    """Use the selected condition to describe a symbolic unverified example."""
    contract = params["contract"]
    kind = params["prototype"]
    if kind == "M1":
        if contract.get("tool_order"):
            order = contract["handling_sequence"]
            pick = order[0 if contract["tool_order"] == "first" else -1]
            return [{"action": "observe_ordered_handling"}, _place(pick, contract["destination"])]
        chosen = contract["used_tool"]
        unused = next(name for name in contract["tools"] if name != chosen)
        return [{"action": "observe_use"}, _place(chosen, contract["used_region"]),
                _place(unused, contract["clean_region"])]
    if kind == "M2":
        order = enumerate_allocations(contract["units"], contract["orders"])[0]
        return [{"action": "read_package_quantities"},
                *[_place(name, region) for name, region in order.items() if region != "stock"]]
    if kind == "H2":
        obstruction = contract["obstruction"]
        actions = [_place(obstruction, contract["storage"]), _place(contract["payload"], contract["delivery"]),
                   {"action": "observe_post_delivery_worksite", "region": contract["work_region"]}]
        if contract["disturbance"]:
            actions.append(_place(obstruction, contract["storage"]))
        return actions
    if kind == "H3":
        opening = [{"action": "open", "object": contract["compartment"]}] if contract.get("compartment") else []
        deficit = max(0, contract["target_count"] - (contract["initial_stock"] - 1))
        return [*opening, {"action": "inspect_revised_stock", "region": contract["stock_region"]},
                *[_place(name, contract["stock_region"]) for name in contract["supply"][:deficit]]]
    if kind == "H4":
        return [{"action": "inspect_target_clearance", "region": contract["target_region"]},
                *[_place(name, contract["storage_region"]) for name in contract["required_clearance_blockers"]],
                _place(contract["target"], contract["target_region"]), {"action": "withdraw_gripper"}]
    if kind == "H5":
        region = contract["primary"] if contract["primary_available"] else contract["fallback"]
        return [{"action": "inspect", "region": contract["primary"]}, _place(contract["payload"], region)]
    if kind == "M4":
        schedule = enumerate_schedules(contract["jobs"], contract["handling_s"])["witnesses"][0]
        return [{**step, "action": step["operation"]} for step in schedule]
    if kind == "HISTORY_COLLECTION":
        return [{"action": "survey_in_order", "regions": list(params["target_regions"].values())},
                {"action": "submit_survey"}, {"action": "read_delayed_request"},
                {"action": "retrieve_requested_first_encounters", "region": params["destination_key"]}]
    return [{"action": "inspect_comparison_contents", "regions": params["box_regions"]},
            {"action": "submit_survey"},
            {"action": "inspect_revised_comparison_contents", "regions": params["box_regions"]},
            {"action": "report_change", "answer": params["temporal_branch"].replace("_", " ")},
            *[_place(name, region) for name, region in params["recovery"].items()],
            {"action": "done"}]
