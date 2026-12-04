"""Evaluate native inventory surveys and compare an unobserved scene change.

Run the named scenes with `worldleague template-fixture --definition FILE`.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
import math
from pathlib import Path

from worldleague.authoring.io import write_json
from worldleague.candidates.events import CandidateEvents
from worldleague.candidates.high import BOTTOM_TOLERANCE_M, MAX_SAMPLE_GAP_S, STABLE_SECONDS, _placed, _preserved, _stable
from worldleague.candidates.native import CandidateEvaluator
from worldleague.candidates.observations import CandidateObservationEvidence
from worldleague.native.esi_temporal_phases import measured_change_branch

from .interactiveworld_candidates import _set, arr
from .inventory_candidates import placement_slots
from .partial_occlusion import _placement_measurements
from .wia_history_collection import HistoryCollectionEvaluator


class InventoryHistoryEvaluator(HistoryCollectionEvaluator):
    """Use native visual receipts, then reuse the delayed history query and scorer."""

    def __init__(self, session, controller, config, output):
        super().__init__(session, controller, config, output)
        self.measurement = CandidateEvaluator(session, controller, config, Path(output) / "frames")
        self.vision = CandidateObservationEvidence(session, self.parameters)

    def _observe(self, observation):
        frame = self.measurement.measure()
        view = self.vision.record(observation, frame)
        self.visual_available = view["status"] == "complete"
        target_names = set(self.parameters["target_keys"])
        visible = target_names.intersection(view["visible_names"])
        position = arr(self.session.robot.get_position_orientation()[0])[:2]
        view_distances = sorted((math.dist(position, self.parameters["target_approaches"][key]), key) for key in visible)
        selected = None
        if view_distances and view_distances[0][0] <= 2.:
            unique = len(view_distances) == 1 or not math.isclose(view_distances[0][0], view_distances[1][0], abs_tol=.005)
            selected = view_distances[0][1] if unique else None
        if self.frozen is None and self.visual_available and selected is not None and selected not in self.seen:
            self.history.append({"key": selected, "snapshot_id": observation.snapshot_id,
                                 "action_step": observation.action_step,
                                 "evidence": {"mechanism": "Visible native item at nearest marked inspection area",
                                              "approach_distance_m": view_distances[0][0]}})
            self.seen.add(selected)
        self.last_boundary = (observation.snapshot_id, observation.action_step)
        return {"available": self.visual_available, "selected_observation": selected, "visible_targets": sorted(visible)}

    def _placement(self, key):
        lookup = self.session.env.scene.object_registry
        target = lookup("name", self.config["bindings"][key])
        region = self.session.candidate_state["regions"][self.parameters["destination_key"]]
        destination = lookup("name", region["support"])
        config = {"parameters": {"placement_relation": "ontop"}}
        measured = _placement_measurements(self.session, self.controller, config, target, destination)
        inside_region = _placed(self.measurement.measure(), target.name, self.parameters["destination_key"])
        measured["destination_relation"] = inside_region if measured["destination_relation"] is True else measured["destination_relation"]
        measured["target_dynamic_collidable"] = not target.visual_only and not target.fixed_base
        return measured


def _member(session, frame, name, region):
    from omnigibson.object_states import Inside

    placed = _placed(frame, name, region)
    if placed is not True or not frame["regions"][region].get("interior"):
        return placed
    lookup = session.env.scene.object_registry
    obj = lookup("name", name)
    support = lookup("name", frame["regions"][region]["support"])
    return bool(obj.states[Inside].get_value(support))


def place_comparison_trays(session, parameters):
    """Place the three shallow native comparison trays and measure their floors."""
    from .active_layout import _support_ray_surface

    initial = deepcopy(parameters)
    lookup = session.env.scene.object_registry
    sim = session.pipeline.og.sim
    floor_receipts = {}
    for region, placement in parameters["comparison_trays"].items():
        name = "comparison_" + region
        tray = lookup("name", name)
        x, y, support_z = placement["center"]
        _set(tray, [x, y, support_z + .05], [0., 0., 0., 1.])
        sim.step()
        position = arr(tray.get_position_orientation()[0]).copy()
        position[:2] += [x, y] - arr(tray.aabb_center)[:2]
        position[2] += support_z - arr(tray.aabb[0])[2] + .002
        _set(tray, position)
    for _ in range(20):
        sim.step()
    for region in parameters["comparison_trays"]:
        tray = lookup("name", "comparison_" + region)
        bounds = [arr(row) for row in tray.aabb]
        x, y = arr(tray.aabb_center)[:2].tolist()
        floor = _support_ray_surface(tray, tray, [x, y, float(bounds[1][2]) + .03],
                                    [x, y, float(bounds[0][2]) - .02], "comparison_tray_floor")
        z = floor["surface_z_m"]
        slot = placement_slots(initial)[initial["regions"][region]]
        slot["center"] = [x, y, z]
        _set(lookup("name", "zone_" + region), [x, y, z + .001])
        floor_receipts[region] = floor
    initial["objects"] = [row for row in initial["objects"] if not row["name"].startswith("comparison_box_")]
    return initial, floor_receipts


def align_survey_surfaces(session, parameters):
    """Align staged survey items to the local collision face where it can be measured."""
    from .active_layout import _support_ray_surface

    actual = deepcopy(parameters)
    lookup = session.env.scene.object_registry
    for name, region in parameters["target_regions"].items():
        slot = placement_slots(actual)[actual["regions"][region]]
        x, y, z = slot["center"]
        try:
            measured = _support_ray_surface(lookup("name", name), lookup("name", slot["support"]),
                                            [x, y, z + .04], [x, y, z - .04], "survey_surface")
        except ValueError:
            continue
        slot["center"][2] = measured["surface_z_m"]
        _set(lookup("name", "zone_" + region), [x, y, slot["center"][2] + .001])
    return actual


class ChangePhase:
    """Apply one world-side event while leaving robot and native supports in place."""

    def __init__(self, session, parameters):
        self.session, self.parameters = session, parameters
        self.phase, self.prepared_boundary, self.transition = "phase_1", None, None
        self.survey_violation = False
        self.failed = False
        self.events = CandidateEvents(session, parameters)
        for name in parameters["offstage_items"]:
            self._park(name)

    def _park(self, name):
        obj = self.events._owned(name)
        obj.disable_gravity()
        obj.visible = False
        index = next(i for i, row in enumerate(self.parameters["objects"]) if row["name"] == name)
        self.events._set(obj, [1000. + 2.5 * index, 1000., 120.], [0., 0., 0., 1.])

    def _set_region(self, name, region):
        obj = self.events._owned(name)
        position, orientation = [arr(value) for value in obj.get_position_orientation()]
        lo, hi = [arr(value) for value in obj.aabb]
        destination = self.events.state["regions"][region]
        zone_lo, zone_hi = destination["aabb"]
        xy = [position[axis] + (zone_lo[axis] + zone_hi[axis] - lo[axis] - hi[axis]) / 2
              for axis in range(2)]
        obj.enable_gravity()
        obj.visible = True
        self.events._set(obj, [*xy, position[2] + destination["support_z"] - lo[2] + .001], orientation)

    def _flush_transforms(self, objects):
        """Synchronize authored event poses to USD at the current simulation time."""
        from omnigibson.prims.xform_prim import XFormPrim
        from omnigibson.utils.usd_utils import PoseAPI

        poses = {name: obj.get_position_orientation() for name, obj in objects.items()}
        sim = self.events.sim
        sim.pi.update_simulation(elapsedStep=0, currentTime=sim.current_time)
        for name, obj in objects.items():
            position, orientation = poses[name]
            obj.set_position_orientation(position=position, orientation=orientation)
            XFormPrim.set_position_orientation(obj.root_link, position=position, orientation=orientation, frame="world")
            obj.keep_still()
        PoseAPI.invalidate()
        PoseAPI._refresh()

    def measure(self, *, geometric=False):
        frame = self.events._measure()
        contents = {}
        for region in self.parameters["box_regions"]:
            if geometric:
                zone = frame["regions"][region]["aabb"]
                present = [name for name, props in frame["objects"].items()
                           if abs(props["aabb"][0][2] - zone[0][2]) <= BOTTOM_TOLERANCE_M
                           and all(zone[0][i] <= props["aabb"][0][i] <= props["aabb"][1][i] <= zone[1][i]
                                   for i in range(2))]
            else:
                present = [name for name in frame["objects"] if _member(self.session, frame, name, region) is True]
            contents[region] = present[0] if len(present) == 1 else None
            if len(present) > 1:
                return {"phase": self.phase, "slots": contents, "valid": False}
        return {"phase": self.phase, "slots": contents, "valid": True, "frame": frame}

    def advance(self):
        if self.phase != "phase_1" or self.prepared_boundary is None or self.failed:
            raise ValueError("The comparison event requires one prepared Phase 1 boundary.")
        prior = self.measure()
        if not prior["valid"] or prior["slots"] != self.parameters["initial_box_items"]:
            raise ValueError("The native comparison sites do not contain the declared before-event items.")
        desired = dict(self.parameters["initial_box_items"])
        changes = self.parameters["event"]
        objects = {name: self.events._owned(name) for name in changes}
        poses = {name: ([arr(value).tolist() for value in obj.get_position_orientation()], bool(obj.visible))
                 for name, obj in objects.items()}
        try:
            for name, destination in changes.items():
                for region, original in desired.items():
                    if original == name:
                        desired[region] = None
                if destination is None:
                    self._park(name)
                else:
                    self._set_region(name, destination)
                    desired[destination] = name
            self.phase = "phase_2"
            if objects:
                self._flush_transforms(objects)
            current = self.measure(geometric=True)
            if not current["valid"] or current["slots"] != desired:
                raise ValueError("The native comparison event failed to produce the declared contents.")
            self.transition = {"before": prior["slots"], "after": current["slots"], "reason": "phase_boundary",
                               "branch": measured_change_branch(prior["slots"], current["slots"])}
            return self.transition
        except BaseException:
            self.failed = True
            self.phase = "phase_1"
            for name, (pose, visible) in poses.items():
                obj = objects[name]
                obj.visible = visible
                if visible:
                    obj.enable_gravity()
                else:
                    obj.disable_gravity()
                self.events._set(obj, *pose)
            if objects:
                self._flush_transforms(objects)
            raise


def install_change(session, parameters):
    session.temporal_phase_controller = ChangePhase(session, parameters)


def _inspected_boxes(params, view, contents):
    visible = set(view["visible_names"])
    return {box for box in params["box_regions"] if "zone_" + box in visible
            and (contents.get(box) is None or contents[box] in visible)}


class InventoryChangeEvaluator:
    """Require delivered comparisons, an answer and stable native restoration."""

    def __init__(self, session, controller, config, output):
        self.session, self.output = session, Path(output)
        self.parameters = config["parameters"]
        self.phase = session.temporal_phase_controller
        self.measurement = CandidateEvaluator(session, controller, config, self.output / "native")
        self.vision = CandidateObservationEvidence(session, self.parameters)
        self.history = deque()
        self.coverage = {"phase_1": set(), "phase_2": set()}
        self.initial = self.reference = self.boundary = self.answer = None
        self.lifted = set()
        self.preserved = True
        self.visual_available = {"phase_1": False, "phase_2": False}

    def begin_episode(self, observation):
        self.initial = self.measurement.measure()
        return self.record(observation)

    def prepare_phase_transition(self, observation):
        self.record(observation)
        if self.phase.phase != "phase_1" or set(self.parameters["box_regions"]) - self.coverage["phase_1"]:
            raise ValueError("Phase 1 requires an informative mounted observation of each comparison box.")
        if not self.preserved:
            raise ValueError("An item moved during the read-only comparison survey.")
        self.phase.prepared_boundary = self.boundary

    def report_answer(self, answer, observation):
        if self.phase.phase != "phase_2":
            raise ValueError("A comparison answer requires Phase 2.")
        self.answer = "_".join(answer.strip().lower().split())

    def _sample(self, frame):
        names = list(frame["objects"])
        if self.phase.phase == "phase_1":
            held = any(row["held"] is True for row in frame["objects"].values())
            self.preserved &= not held and _preserved([self.initial, frame], names) is True
            self.phase.survey_violation = not self.preserved
            return
        if self.reference is None:
            self.reference = deepcopy(frame)
        correct = set(self.parameters["recovery"])
        held = {name for name, row in frame["objects"].items() if row["held"] is True}
        self.preserved &= held <= correct and _preserved([self.reference, frame], list(set(names) - correct)) is True
        self.lifted.update(held & correct)
        if not self.history or self.history[-1]["time_s"] < frame["time_s"]:
            self.history.append(frame)
        while len(self.history) > 1 and frame["time_s"] - self.history[1]["time_s"] > STABLE_SECONDS + MAX_SAMPLE_GAP_S:
            self.history.popleft()

    def sample_step(self):
        if self.initial is not None:
            self._sample(self.measurement.measure())

    def record(self, observation, *, action=None):
        if self.initial is None:
            return None
        frame = self.measurement.measure()
        self._sample(frame)
        self.boundary = observation.snapshot_id, observation.action_step
        current = self.phase.phase
        view = self.vision.record(observation, frame)
        self.visual_available[current] |= view["status"] == "complete"
        if current == "phase_1":
            contents = self.parameters["initial_box_items"]
        else:
            contents = self.phase.transition["after"]
        self.coverage[current].update(_inspected_boxes(self.parameters, view, contents))
        coverage = all(set(self.parameters["box_regions"]) <= seen for seen in self.coverage.values())
        expected = self.phase.transition and self.phase.transition["branch"]
        recovery = self.parameters["recovery"]
        placed = bool(self.history) and all(
            _stable(list(self.history), name, region) is True and _member(self.session, frame, name, region) is True
            for name, region in recovery.items()
        )
        checks = {
            "survey_and_comparison_observed": coverage,
            "native_branch": expected == self.parameters["temporal_branch"],
            "answer": expected is not None and expected == self.answer,
            "correct_objects_carried": self.lifted == set(recovery),
            "restored": placed,
            "preserved": self.preserved,
        }
        items = []
        for key, completed in checks.items():
            kind = ("semantic_answer" if key == "answer" else "terminal_condition"
                    if key in ("restored", "preserved") else "checkpoint")
            available = key != "survey_and_comparison_observed" or self.visual_available[current]
            items.append({"id": key, "kind": kind, "completed": completed,
                          "evaluation_validity": "valid" if available else "unavailable"})
        value = {"schema": "inventory_change_v3", "phase": current, "snapshot_id": observation.snapshot_id,
                 "action_step": observation.action_step, "native_change": self.phase.transition,
                 "physical_branch": self.parameters["temporal_branch"],
                 "checks": checks, "coverage": {name: sorted(seen) for name, seen in self.coverage.items()},
                 "task_success": all(checks.values()), "constraints_satisfied": self.preserved, "completion_items": items,
                 "evaluation_validity": "complete" if all(self.visual_available.values()) else "unavailable"}
        write_json(self.output / "state.json", value)
        return value


def create_evaluator(session, controller, config, output):
    if config["parameters"]["prototype"] == "HISTORY_COLLECTION":
        return InventoryHistoryEvaluator(session, controller, config, output)
    return InventoryChangeEvaluator(session, controller, config, output)
