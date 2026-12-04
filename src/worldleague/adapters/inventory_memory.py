"""Run inventory-bound memory and constraint tasks through the normal scene loader."""

from __future__ import annotations

from copy import deepcopy

from . import inventory_candidates


postprocess_joint_world = inventory_candidates.postprocess_joint_world


def configure_scene(config, parameters):
    if parameters.get("comparison_trays"):
        parameters = deepcopy(parameters)
        for item in parameters["objects"]:
            if item["name"] not in parameters["initial_box_items"].values():
                continue
            item["slot"] = len(inventory_candidates.placement_slots(parameters))
            inventory_candidates.placement_slots(parameters).append({"center": [1000. + item["slot"], 1000., .2]})
    return inventory_candidates.configure_scene(config, parameters)


def initialize_scene(session, parameters):
    contract = parameters["contract"]
    if contract.get("stock_visibility") == "closed":
        from omnigibson.object_states import Open

        unit = session.env.scene.object_registry("name", contract["compartment"])
        if Open not in unit.states or not unit.states[Open].set_value(False, fully=True):
            raise ValueError("The bound native compartment did not close during initialization.")
    initial = parameters
    if parameters.get("comparison_trays"):
        from .inventory_memory_history import place_comparison_trays

        initial, tray_receipt = place_comparison_trays(session, parameters)
    elif parameters["prototype"] == "HISTORY_COLLECTION":
        from .inventory_memory_history import align_survey_surfaces

        initial = align_survey_surfaces(session, parameters)
    receipt = inventory_candidates.initialize_scene(session, initial)
    if parameters.get("comparison_trays"):
        receipt["comparison_tray_floors"] = tray_receipt
    if parameters["prototype"] == "TEMPORAL_CHANGE":
        from .inventory_memory_history import install_change

        install_change(session, parameters)
    return receipt


def create_evaluator(session, controller, config, output):
    prototype = config["parameters"]["prototype"]
    if prototype in ("HISTORY_COLLECTION", "TEMPORAL_CHANGE"):
        from .inventory_memory_history import create_evaluator as history_evaluator

        return history_evaluator(session, controller, config, output)
    return inventory_candidates.create_evaluator(session, controller, config, output)
