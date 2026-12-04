"""Measure controlled ramp trials followed by a delivery or by sorting matching spares.

Used by worldleague scene --help.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .inclined_comparison import InclinedComparisonEvaluator, qualified_fastest
from .physical_dynamics_inclined_plane import _array, _native_time, _pose
from worldleague.authoring.io import write_json


def retention_destinations(records, spares, destinations):
    """Assign each spare to the destination for its completed trial's outcome."""
    if not all(trial in records and records[trial]['valid'] for trial in spares.values()):
        return {}
    return {spare: destinations['retained' if records[trial]['final_in_receiver'] else 'not_retained']
            for spare, trial in spares.items()}


def _on_receiver(obj, receiver, row):
    from omnigibson.object_states import Touching

    lower, upper = (_array(value) for value in receiver.aabb)
    return bool(np.all(np.array(row['aabb_min'])[:2] >= lower[:2] - .003) and
                np.all(np.array(row['aabb_max'])[:2] <= upper[:2] + .003) and
                obj.states[Touching].get_value(receiver))


def _stationary(row, grasp):
    return (row['linear_speed_m_s'] <= .02 and row['angular_speed_rad_s'] <= .1 and
            grasp.get('object_name') is None and grasp.get('release_pending') is False)


def initialize_scene(session, parameters):
    """Label the two fixed sorting destinations during native scene setup."""
    from worldleague.candidates.labels import add_region_labels

    regions = {}
    for name, label in parameters['destination_labels'].items():
        obj = session.env.scene.object_registry('name', name)
        regions[label] = {'support': name, 'aabb': [_array(value).tolist() for value in obj.aabb]}
    session.ramp_label_textures = TemporaryDirectory(prefix='worldleague-ramp-labels-')
    return add_region_labels(session, regions, Path(session.ramp_label_textures.name))


class InventoryRampEvaluator(InclinedComparisonEvaluator):
    def __init__(self, session, controller, config, output):
        super().__init__(session, controller, config, output)
        self.outcome_destinations = self.p.get('outcome_destinations')
        self.sort_assignments = {}
        self.sorted_since = {}

    def _sample_sort(self, now, grasp):
        for spare, destination in self.sort_assignments.items():
            obj = self.objects[spare]
            pose = _pose(obj)
            if _stationary(pose, grasp) and _on_receiver(obj, self.objects[destination], pose):
                self.sorted_since.setdefault(spare, now)
            else:
                self.sorted_since.pop(spare, None)

    def _sample(self):
        if not self.active:
            return
        now = _native_time()['time_s']
        if now == self.last_clock:
            return
        if self.last_clock is not None and now < self.last_clock:
            raise ValueError('Native clock moved backward.')
        self.last_clock = now
        control = self.controller.geometric_rearrangement_evidence()
        if control.get('available') is not True:
            raise ValueError('Native public-control evidence is unavailable.')
        self.constraints_ok &= control.get('state_setter_used') is False
        grasp = self.controller.debug_gripper_state()
        if (not isinstance(grasp, dict) or 'object_name' not in grasp
                or any(type(grasp.get(k)) is not bool for k in ('holding', 'constraint_active', 'release_pending'))):
            raise ValueError('Native ramp grasp history is unavailable.')
        names = {obj.name: key for key, obj in self.objects.items()}
        held = names.get(grasp.get('object_name')) if grasp.get('holding') and grasp.get('constraint_active') else None
        if held is not None and held not in self.trials and held not in self.spares:
            self.constraints_ok = False
        for key in self.p['apparatus_keys']:
            pose = _pose(self.objects[key])
            initial = self.initial[key]
            self.constraints_ok &= bool(np.linalg.norm(np.array(pose['position']) - initial['position']) <= .005 and
                np.allclose(pose['scale'], initial['scale']) and
                abs(float(np.dot(pose['quaternion_xyzw'], initial['quaternion_xyzw']))) >= .9999)
        if held in self.spares and self.frozen is None:
            self.frozen = deepcopy(self.records)
            if self.outcome_destinations is not None:
                self.sort_assignments = retention_destinations(self.frozen, self.spares, self.outcome_destinations)
        if self.frozen is not None and held in self.trials:
            self.constraints_ok = False
        if self.outcome_destinations is not None and self.frozen is not None:
            self._sample_sort(now, grasp)
            return
        tracked = self.trials if self.outcome_destinations is not None else [*self.trials, *self.spares]
        for key in tracked:
            row = self._measure(key)
            if held == key:
                self.traces.pop(key, None)
                self.receiver_since.pop(key, None)
                self.held_ready[key] = row['release_ready']
                continue
            if self.last_held == key and grasp.get('release_pending') is False:
                if self.held_ready.get(key):
                    self.traces[key] = {'release_time': now, 'last_time': now, 'samples': 0,
                        'valid': True, 'arrival_s': None, 'complete': False}
                else:
                    self.traces.pop(key, None)
            trace = self.traces.get(key)
            if trace is None:
                continue
            if not trace['complete']:
                trace['valid'] &= bool(now - trace['last_time'] <= .1 and not row['interference'])
                trace['last_time'], trace['samples'] = now, trace['samples'] + 1
                if row['in_receiver'] and trace['arrival_s'] is None:
                    trace['arrival_s'] = now - trace['release_time']
                if now - trace['release_time'] >= self.p['trial_duration_s']:
                    trace['complete'] = True
                    if key in self.trials and self.frozen is None:
                        self.records[key] = {**deepcopy(trace), 'valid': bool(trace['valid'] and trace['samples'] >= 30),
                            'final_in_receiver': row['in_receiver']}
            stable = row['in_receiver'] and not row['interference'] and _stationary(row, grasp)
            if stable:
                self.receiver_since.setdefault(key, now)
            else:
                self.receiver_since.pop(key, None)
        # The motor release can span several samples after the constraint clears.
        # Retain its identity until release completion so this edge is not lost.
        if held is not None or grasp.get('release_pending') is False:
            self.last_held = held

    def sample_step(self):
        self._sample()

    def _delivery(self):
        deliveries = [spare for spare in self.spares
                      if spare in self.receiver_since and self.last_clock - self.receiver_since[spare] >= 1.
                      and self.traces.get(spare, {}).get('complete') and self.traces[spare]['valid']]
        selected = deliveries[0] if len(deliveries) == 1 else None
        winners = qualified_fastest(self.frozen or {}, self.trials, self.p['arrival_tie_tolerance_s'])
        return selected, self.spares.get(selected) in winners

    def record(self, observation, *, action=None):
        from worldleague.tasks.completion import progress
        self._sample()
        complete = all(key in self.records and self.records[key]['valid'] for key in self.trials)
        items = [{'id': 'controlled_trials', 'kind': 'checkpoint', 'completed': complete, 'evaluation_validity': 'valid'}]
        selected = None
        if self.outcome_destinations is None:
            selected, qualified = self._delivery()
            items.extend([
                {'id': 'evidence_based_spare_selection', 'kind': 'checkpoint', 'completed': qualified,
                 'evaluation_validity': 'valid'},
                {'id': 'ramp_delivery', 'kind': 'terminal_condition', 'completed': selected is not None,
                 'evaluation_validity': 'valid'},
            ])
            goal_met = qualified
        else:
            goal_met = bool(self.sort_assignments) and all(
                key in self.sorted_since and self.last_clock - self.sorted_since[key] >= 1.
                for key in self.sort_assignments)
            items.append({'id': 'retention_sort', 'kind': 'terminal_condition', 'completed': goal_met,
                          'evaluation_validity': 'valid'})
        value = {'schema': 'inclined_comparison_v1', 'snapshot_id': observation.snapshot_id,
            'action_step': observation.action_step, 'completion_items': items, 'evaluation_validity': 'complete',
            'task_success': bool(self.constraints_ok and complete and goal_met),
            'constraints_satisfied': bool(self.constraints_ok), 'trial_records': self.records,
            'frozen_selection_evidence': self.frozen, 'selected_spare': selected,
            'release_traces': self.traces}
        if self.outcome_destinations is not None:
            if self.frozen is not None:
                value['sort_assignments'] = self.sort_assignments
            if complete:
                value['retained_trial_types'] = sorted(pair['label'] for pair in self.p['candidate_pairs']
                    if self.records[pair['trial']]['final_in_receiver']) or ['none']
        value.update(progress(value))
        write_json(self.output / 'state.json', value)
        return value


def create_evaluator(session, controller, config, output):
    return InventoryRampEvaluator(session, controller, config, output)
