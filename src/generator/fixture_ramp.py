"""Measure an opt-in named ramp fixture. Call measure_ramp(session, task, folder) after reset."""

from collections import defaultdict
from copy import deepcopy
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from worldleague.adapters.inclined_comparison import _under, qualified_fastest
from worldleague.adapters.inventory_ramp import InventoryRampEvaluator, _stationary, retention_destinations
from worldleague.tasks.interaction_setup import array as native_array
from worldleague.adapters.physical_dynamics_inclined_plane import _array, _friction, _native_time, _pose


_EMPTY_GRASP = {'object_name': None, 'release_pending': False}
_RELEASE_CLEARANCE_M = .002
_RECEIVER_DWELL_S = 1.


def _place_at_rest(obj, position, orientation):
    import torch

    obj.set_position_orientation(position=torch.tensor(position, dtype=torch.float32),
                                 orientation=torch.tensor(orientation, dtype=torch.float32))
    obj.keep_still()
    obj.wake()


def _ramp_start(obj, origin, rotation, quaternion, p):
    position, current_q = (_array(value) for value in obj.get_position_orientation())
    points = np.concatenate([_array(link.collision_boundary_points_world) for link in obj.links.values()
                             if link.collision_boundary_points_world is not None])
    local = Rotation.from_quat(current_q).inv().apply(points - position)
    projected = rotation.inv().apply(Rotation.from_quat(quaternion).apply(local))
    midpoint = (projected.min(axis=0) + projected.max(axis=0)) / 2
    target = np.array([p['release_local_x_m'] - midpoint[0], -midpoint[1],
                       p['ramp_dimensions_m'][2] / 2 + _RELEASE_CLEARANCE_M - projected[:, 2].min()])
    return origin + rotation.apply(target)


def _top_contacts(obj, ramp, origin, rotation, half_z):
    contacts = []
    for contact in obj.contact_list():
        external = [str(body) for body in (contact.body0, contact.body1) if not _under(body, obj.prim_path)]
        if not external or not all(_under(body, ramp.prim_path) for body in external):
            continue
        point = rotation.inv().apply(native_array(contact.position) - origin)
        normal = rotation.inv().apply(native_array(contact.normal))
        if abs(point[2] - half_z) <= .01 and abs(normal[2]) >= .5:
            contacts.append({'position_ramp_m': point.tolist(), 'normal_ramp': normal.tolist()})
    return contacts


def _observe_drop(evaluator, hold, key, orientation, origin, rotation, dwell):
    p = evaluator.p
    obj, ramp = evaluator.objects[key], evaluator.objects['ramp']
    start = _ramp_start(obj, origin, rotation, orientation, p)
    _place_at_rest(obj, start, orientation)
    release = _pose(obj)
    released = _native_time()['time_s']
    deadline = p['trial_duration_s']
    started_at_rest = release['linear_speed_m_s'] <= .05 and release['angular_speed_rad_s'] <= .2
    trace = {'release_time': released, 'last_time': released, 'samples': 0,
             'valid': started_at_rest, 'arrival_s': None, 'complete': False}
    top_contact, ready_s, arrival_s, stable_since, last = None, None, None, None, None
    interference = set()
    for _ in range(math.ceil((deadline + dwell) / hold.dt) + 2):
        hold.step_base_debug()
        now = _native_time()['time_s']
        elapsed = now - released
        last = evaluator._measure(key)
        if top_contact is None:
            contacts = _top_contacts(obj, ramp, origin, rotation, p['ramp_dimensions_m'][2] / 2)
            if contacts:
                top_contact = {'time_s': elapsed, 'contacts': contacts,
                               'linear_speed_m_s': last['linear_speed_m_s'],
                               'angular_speed_rad_s': last['angular_speed_rad_s']}
        if ready_s is None and last['release_ready']:
            ready_s = elapsed
        if arrival_s is None and last['in_receiver']:
            arrival_s = elapsed
        if not trace['complete']:
            interference.update(last['interference'])
            trace['valid'] &= bool(0. < now - trace['last_time'] <= .1 and not last['interference'])
            trace['last_time'], trace['samples'] = now, trace['samples'] + 1
            trace['arrival_s'] = arrival_s
            if elapsed >= deadline - 1e-8:
                trace.update(complete=True, final_in_receiver=last['in_receiver'])
        if last['in_receiver'] and not last['interference'] and _stationary(last, _EMPTY_GRASP):
            if stable_since is None:
                stable_since = now
        else:
            stable_since = None
        if elapsed >= deadline + dwell - 1e-8:
            break
    trace['valid'] &= bool(trace['complete'] and trace['samples'] >= 30 and top_contact is not None)
    end = np.asarray(last['position'])
    return {'binding': key, 'name': obj.name, 'release_pose': release, 'started_at_rest': started_at_rest,
            'first_top_face_contact': top_contact,
            'release_ready_sample_s': ready_s, 'first_receiver_s': arrival_s,
            'stable_since_native_time_s': stable_since,
            'receiver_dwell_s': now - stable_since if stable_since is not None else 0.,
            'final_native_time_s': now, 'ended_in_receiver': last['in_receiver'],
            'interference': sorted(interference), 'displacement_m': float(np.linalg.norm(end - start)),
            'trace': trace}


def _sort_spares(evaluator, hold, records):
    assignments = retention_destinations(records, evaluator.spares, evaluator.outcome_destinations)
    if not assignments:
        return {'condition_met': False, 'reason': 'The completed fixture trials are unavailable.'}
    groups = defaultdict(list)
    for spare, tray in assignments.items():
        groups[tray].append(spare)
    for tray, keys in groups.items():
        low, high = (_array(value) for value in evaluator.objects[tray].aabb)
        shapes = [_pose(evaluator.objects[key]) for key in keys]
        widths = [shape['aabb_max'][0] - shape['aabb_min'][0] for shape in shapes]
        available = float(high[0] - low[0]) - sum(widths)
        gap = available / (len(shapes) + 1)
        cursor = low[0] + gap
        for key, shape, width in zip(keys, shapes, widths):
            corner = np.asarray(shape['aabb_min'])
            centre = (corner + shape['aabb_max']) / 2
            destination = np.array([cursor + width / 2, (low[1] + high[1]) / 2, high[2] + _RELEASE_CLEARANCE_M])
            position = np.asarray(shape['position']) + destination - np.r_[centre[:2], corner[2]]
            _place_at_rest(evaluator.objects[key], position, shape['quaternion_xyzw'])
            cursor += width + gap
    evaluator.sort_assignments = assignments
    for _ in range(math.ceil(1.35 / hold.dt)):
        hold.step_base_debug()
        now = _native_time()['time_s']
        evaluator._sample_sort(now, _EMPTY_GRASP)
    dwell = {key: now - evaluator.sorted_since[key] if key in evaluator.sorted_since else 0. for key in assignments}
    return {'assignments': assignments, 'receiver_dwell_s': dwell,
            'condition_met': all(seconds >= _RECEIVER_DWELL_S for seconds in dwell.values())}


def _deliver_spare(evaluator, hold, records, winners, origin, rotation):
    if not winners:
        return {'qualified_by_delivery_rule': False, 'reason': 'No valid fixture trial stayed in the receiver.'}
    selected = next(key for key, trial in evaluator.spares.items() if trial == winners[0])
    unrelated = next(key for key in evaluator.spares if key != selected)
    before = _pose(evaluator.objects[unrelated])
    table_x = evaluator.initial['candidate_table']['position'][0]
    dx = .10 if before['position'][0] < table_x else -.10
    _place_at_rest(evaluator.objects[unrelated], np.asarray(before['position']) + [dx, 0., 0.],
                   before['quaternion_xyzw'])
    hold.step_base_debug()
    orientation = evaluator.initial[evaluator.spares[selected]]['quaternion_xyzw']
    drop = _observe_drop(evaluator, hold, selected, orientation, origin, rotation, _RECEIVER_DWELL_S)
    after = _pose(evaluator.objects[unrelated])
    evaluator.frozen = deepcopy(records)
    evaluator.traces[selected] = drop['trace']
    evaluator.last_clock = drop['final_native_time_s']
    if drop['stable_since_native_time_s'] is not None:
        evaluator.receiver_since[selected] = drop['stable_since_native_time_s']
    delivered, qualified = evaluator._delivery()
    return {'moved_spare': unrelated, 'moved_spare_start_position_m': before['position'],
            'moved_spare_end_position_m': after['position'],
            'moved_spare_displacement_m': float(np.linalg.norm(np.asarray(before['position']) - after['position'])),
            'released_spare': selected, 'release_observation': drop,
            'selected_spare_by_delivery_rule': delivered, 'qualified_by_delivery_rule': qualified}


def measure_ramp(session, task, folder):
    """Measure fixture gravity trials and apply the relevant selection or sorting rule."""
    from worldharness.sim.esi_base import R1BaseController

    private = task.definition.private
    config = {'bindings': {key: binding.name for key, binding in private.bindings.items()},
              'parameters': private.evaluation.parameters}
    evaluator = InventoryRampEvaluator(session, None, config, Path(folder))
    p, objects = evaluator.p, evaluator.objects
    evaluator.initial = {key: _pose(obj) for key, obj in objects.items()}
    hold = R1BaseController(session)
    origin, quaternion = (_array(value) for value in objects['ramp'].get_position_orientation())
    rotation = Rotation.from_quat(quaternion)
    candidates, records = {}, {}
    try:
        for pair in p['candidate_pairs']:
            trial = pair['trial']
            initial = evaluator.initial[trial]
            drop = _observe_drop(evaluator, hold, trial, initial['quaternion_xyzw'], origin, rotation, 0.)
            records[trial] = drop['trace']
            candidates[pair['label']] = drop
            _place_at_rest(objects[trial], initial['position'], initial['quaternion_xyzw'])
            hold.step_base_debug()
        tolerance = p['arrival_tie_tolerance_s']
        winners = qualified_fastest(records, evaluator.trials, tolerance)
        labels = {pair['trial']: pair['label'] for pair in p['candidate_pairs']}
        ranking = sorted(({'type': labels[key], 'arrival_s': trace['arrival_s'], 'fastest_within_tolerance': key in winners}
                          for key, trace in records.items() if trace['valid'] and trace['arrival_s'] is not None
                          and trace.get('final_in_receiver')), key=lambda row: row['arrival_s'])
        if evaluator.outcome_destinations is None:
            application = _deliver_spare(evaluator, hold, records, winners, origin, rotation)
        else:
            application = _sort_spares(evaluator, hold, records)
    finally:
        for key in [*evaluator.trials, *evaluator.spares]:
            initial = evaluator.initial[key]
            _place_at_rest(objects[key], initial['position'], initial['quaternion_xyzw'])
        hold.step_base_debug()
    return {'schema': 'named_ramp_fixture_v1', 'alias': task.alias,
            'evidence_scope': ('Native gravity, contact and receiver dwell with fixture pose staging. '
                               'The application reducer uses those measurements. Robot grasp and release events '
                               'require a separate guarded-control episode.'),
            'used_object_pose_setters': True, 'production_episode_scored': False,
            'duration_per_object_s': p['trial_duration_s'], 'initial_clearance_m': _RELEASE_CLEARANCE_M,
            'arrival_tie_tolerance_s': tolerance, 'required_receiver_dwell_s': _RECEIVER_DWELL_S,
            'native_ramp_material': _friction(objects['ramp']), 'candidates': candidates, 'trial_records': records,
            'retained_arrival_ranking': ranking, 'observed_fastest_types': [labels[key] for key in winners],
            'application': application}
