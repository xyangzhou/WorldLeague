"""Measure interactions on named development scenes. Run worldleague template-fixture --help."""

import math
from types import SimpleNamespace

import numpy as np

from worldleague.candidates.observations import CandidateObservationEvidence
from .layouts import array


def _head_view(session, parameters, frame):
    sim = session.pipeline.og.sim
    for _ in range(3):
        sim.render()
    session.invalidate_camera_cache()
    rgb = session._camera_rgb(session.camera_name)
    # The standalone drawer fixture uses the same native head sensor before any controller is created.
    session.robot_camera_registry = {**(getattr(session, 'robot_camera_registry', {}) or {}),
                                     'agentview_rgb': session.camera_name}
    observation = SimpleNamespace(rgb_images=lambda: {'agentview_rgb': rgb})
    return CandidateObservationEvidence(session, parameters).record(observation, frame)


def _frontage(session, target, direction, distance):
    """Place the development robot at the working side for a mounted-camera reading."""
    from scipy.spatial.transform import Rotation
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    xy = np.asarray(target[:2]) + distance * direction
    yaw = math.atan2(-direction[1], -direction[0])
    pos, quat = session.robot.get_position_orientation()
    session.robot.set_position_orientation(pos.new_tensor([*xy, .015]),
                                           quat.new_tensor(Rotation.from_euler('z', yaw).as_quat()))
    session.robot.keep_still()
    for _ in range(3):
        session.pipeline.og.sim.step()
    return xy.tolist()


def _region_center(frame, key):
    return np.mean(frame['regions'][key]['aabb'], axis=0)


def _drawer(session, parameters, folder):
    from worldleague.candidates.drawer_match import DELIVERY, _hardware, _in_storage, _place, evaluate
    from worldleague.candidates.high import STABLE_SECONDS
    from worldleague.candidates.native import CandidateEvaluator

    evaluator = CandidateEvaluator(session, None, {'parameters': parameters}, folder / 'runtime')
    initial = evaluator.measure()
    drawer_center = _region_center(initial, 'drawer_storage')
    # Drawer frontage follows the authored working side of the cabinet.
    heading = array(session.robot.get_position_orientation()[0])[:2] - drawer_center[:2]
    direction = np.zeros(2)
    axis = int(np.argmax(abs(heading)))
    direction[axis] = np.sign(heading[axis])
    bin_center = _region_center(initial, 'receiving_bin')
    bin_viewpoint = _frontage(session, bin_center, direction, .95)
    bin_view = _head_view(session, parameters, evaluator.measure())
    _, joint, _ = _hardware(session, parameters)
    position = joint.get_state()[0]
    for value in np.linspace(float(position[0]), float(joint.upper_limit), 61)[1:]:
        joint.set_pos(position.new_tensor([value]), drive=False)
        session.pipeline.og.sim.step()
    joint.set_vel(position.new_zeros(1), drive=False)
    frame = evaluator.measure()
    center = _region_center(frame, 'drawer_storage')
    viewpoint = _frontage(session, center, direction, .90)
    frame = evaluator.measure()
    opened = _head_view(session, parameters, frame)
    visible = set(bin_view['observed_tags']) | set(opened['observed_tags'])
    session.candidate_state['observed'] = sorted(visible)
    history = [initial, evaluator.measure()]
    contract = parameters['contract']
    selected = contract['selected']
    obj = session.env.scene.object_registry('name', selected)
    _place(obj, bin_center[:2], frame['regions'][DELIVERY]['support_z'])
    sim = session.pipeline.og.sim
    # Place a single named fixture object, then measure support contact through the scoring dwell.
    for _ in range(math.ceil((STABLE_SECONDS + .5) / sim.get_sim_step_dt())):
        sim.step()
        history.append(evaluator.measure())
    goal = evaluate(parameters['prototype'], contract, history[-1], history[:-1])
    return {'closed': initial['drawer'], 'opened': frame['drawer'], 'bin_viewpoint_xy': bin_viewpoint,
            'drawer_viewpoint_xy': viewpoint, 'visible_after_open': opened['visible_names'],
            'observed_marks': sorted(visible), 'bin_view': bin_view['per_view'], 'drawer_view': opened['per_view'],
            'items_in_open_drawer': {n: _in_storage(frame, n) for n in contract['candidates']},
            'staged_delivery': {'selected': selected, 'task_success': goal['task_success'], 'checks': goal['checks']}}


def observe_interaction(session, task, folder):
    """Collect only the named tool, stock or marked-drawer development observation."""
    p = task.definition.private.evaluation.parameters
    c = p.get('contract', {})
    authored = (folder / 'definition' / 'catalogue.json').is_file()
    if 'candidate_pairs' in p and (authored or task.alias == 'T42'):
        from .fixture_ramp import measure_ramp
        return measure_ramp(session, task, folder)
    if p.get('prototype') == 'D2_DRAWER_MATCH':
        return _drawer(session, p, folder)
    if not (c.get('tool_order') or c.get('stock_visibility') or
            p.get('prototype') == 'M1' and authored):
        return None
    from worldharness.r1 import create_controller
    from worldleague.candidates.tool_stock import _stock_placement

    controller, _ = create_controller(session)
    evaluator = session.scene_adapter.create_evaluator(session, controller, folder / 'runtime')
    session.task_evaluator = evaluator
    source = session.observation_source
    source.begin_episode(task.task_text)
    prelude = session._candidate_prelude_controller
    delivered = prelude.mark_delivered()
    frame = prelude.evaluator.measure()
    result = {'public_frames': len(session.candidate_public_history['frames']),
              'observed': delivered['observed_tags_added'],
              'events': [{k: event.get(k) for k in ('type', 'object', 'time_s')} for event in frame['events']]}
    if c.get('tool_order'):
        result['requested_order'] = c['tool_order']
        result['visible_at_handling'] = [(event['object'], event['object'] in record['visual_evidence']['visible_names'])
            for record in prelude.private_records for event in record['frame']['events']
            if event['type'] == 'tool_handled' and event['time_s'] == record['frame']['time_s']]
    if c.get('stock_visibility'):
        def stocked(measurement):
            return [n for n in c['stock'] if _stock_placement(measurement, c, n) is True]
        remaining = stocked(frame)
        initial = prelude.private_records[0]['frame']
        result.update(remaining_count=len(remaining), initial_count=len(stocked(initial)), minimum=c['target_count'])
        if c['stock_visibility'] == 'closed':
            from omnigibson.object_states import Open
            fridge = session.env.scene.object_registry('name', c['compartment'])
            result['closed_after_event'] = not fridge.states[Open].get_value()
            fridge.states[Open].set_value(True, fully=True)
            for _ in range(5):
                session.pipeline.og.sim.step()
            result['opened'] = bool(fridge.states[Open].get_value())
        center = _region_center(frame, c['stock_region'])
        region = frame['regions'][c['stock_region']]
        direction = np.zeros(2)
        if c['stock_visibility'] == 'closed':
            front = region['label_front']
            direction[front['axis']] = front['sign']
        else:
            bounds = np.asarray(region['support_aabb'])
            axis = int(np.argmin((bounds[1] - bounds[0])[:2]))
            position = array(session.robot.get_position_orientation()[0])
            direction[axis] = 1 if position[axis] >= bounds[:, axis].mean() else -1
        result['viewpoint_xy'] = _frontage(session, center, direction, 1.25 if c['stock_visibility'] == 'closed' else 1.)
        frame = prelude.evaluator.measure()
        view = _head_view(session, p, frame)
        prelude.events.on_observation_delivered(frame, set(view['visible_names']))
        result.update(visible_stock=sorted(set(view['visible_names']) & set(remaining)),
                      observed=list(session.candidate_state['observed']), stock_view=view['per_view'])
    if c.get('tool_order') or c.get('stock_visibility'):
        from .fixture_tool_stock import terminal_reading
        result['staged_goal'] = terminal_reading(session, p, prelude)
    return result
