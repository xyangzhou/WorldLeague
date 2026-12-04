"""Arrange direct and reflected cue layouts on measured furniture sites.

Run via ``worldleague template-prepare``.
"""

import math

from common.scene_assets import DESTINATION_REVISION, MATERIAL, PANEL_NAME

from .benchmark_choices import room_function
from .collection import choose
from .scene_workspace import make_base, start_pose, world_half_xy


MODULE = 'worldleague.adapters.inventory_navigation_mirror'
SIZE = (.76, .64, .016)
PADS = {'blue': [.15, .16, .015], 'yellow': [.15, .16, .015]}


def choices(spec, scene, rooms, models):
    from .navigation import BRANCHES

    if not all(_target_models(models).values()):
        return
    for room, record in rooms.items():
        by_id = {site['id']: site for site in record['sites']}
        standing = [site for site in by_id.values() if site['kind'] in ('standing', 'approach')]
        for site in by_id.values():
            if site['kind'] != 'surface' or not site.get('approach_site_id'):
                continue
            hx, hy = world_half_xy(site)
            x, y, z = site['position']
            headroom = site.get('headroom_m')
            if hx < SIZE[0] / 2 or hy < SIZE[1] / 2 or not .53 <= z <= 1.05 or (
                    headroom is not None and headroom < .58):
                continue
            free = [pose for pose in standing if .57 < x - pose['position'][0] < 1.25
                    and abs(y - pose['position'][1]) < .43 and pose['clearance_m'] >= .24]
            if free:
                pose = min(free, key=lambda row: math.dist(row['position'][:2], (x - .76, y)))
                for branch in BRANCHES[spec['id']]:
                    mode, response = branch.removeprefix('mirror_').split('/', 1)
                    layout = 'optical work surface and ' + ('reference' if response.startswith(('selected_', 'reverse_'))
                                                           else 'receiving sites')
                    yield {'branch': branch, 'room': room, 'workspace': room_function(room) + ' / ' + layout,
                           'calibration': 'mounted_' + mode + '_cue', 'site': site['id'], 'pose': pose['id']}


def _cube(name, position, dimensions, color):
    return {'type': 'PrimitiveObject', 'primitive_type': 'Cube', 'name': name, 'category': 'object',
            'size': 1., 'scale': list(dimensions), 'rgba': list(color), 'position': list(position),
            'orientation': [0., 0., 0., 1.], 'fixed_base': True, 'visual_only': False}


def _target_models(models):
    return {key: [row for row in models.get(category, ()) if row['native_type'] == 'rigid'
                  and max(row['dimensions_m']) <= .12]
            for key, category in (('candidate_a', 'apple'), ('candidate_b', 'lemon'))}


def build(spec, scene, rooms, choice, models, rng, alias):
    by_id = {site['id']: site for site in rooms[choice['room']]['sites']}
    site, pose = by_id[choice['site']], by_id[choice['pose']]
    start = start_pose({**pose, 'yaw_rad': 0.0})
    x, y, z = site['position']
    models = {key: choose(rng, eligible) for key, eligible in _target_models(models).items()}
    mode, response = choice['branch'].removeprefix('mirror_').split('/', 1)
    spatial = response.startswith(('selected_', 'reverse_'))
    if spatial:
        operation = 'mirror_reconfigure'
        selected = ('candidate_b' if response == 'selected_nearer' else 'candidate_a'
                    if response == 'selected_farther' else choose(rng, list(models)))
    else:
        operation = ('classify_appearance_deliver' if response == 'deliver according to appearance mode'
                     else 'mirror_select_deliver')
        selected = choose(rng, list(models))
    deck, anchor = 'optical_deck', 'optical_reference'
    cue_x = x + .16 if mode == 'reflected' else x - .21
    hy = float(rng.uniform(.041, .050))
    hz = float(rng.uniform(.060, .078))
    rod_names = {side: 'cue_' + side for side in ('lower_side', 'upper_side', 'floor', 'roof')}
    objects = [_cube(deck, [x, y, z + SIZE[2] / 2], SIZE, [.34, .32, .29, 1]),
               _cube(PANEL_NAME, [x + .348, y, z + .29], [.018, .59, .56], [.95, .95, .95, 1]),
               _cube(anchor, [x + .22, y - .25, z + .049], [.049, .052, .06], [.16, .79, .18, 1])]
    for color, sign in (('blue', -1), ('yellow', 1)):
        rgba = [.12, .38, .92, 1] if color == 'blue' else [.91, .75, .12, 1]
        objects.append(_cube('optical_' + color, [x - .255, y + sign * .205, z + .024], PADS[color], rgba))
    for side, name in rod_names.items():
        size = [.012, .012, 2 * hz + .012] if side.endswith('side') else [.012, 2 * hy + .012, .012]
        objects.append(_cube(name, [cue_x, y, z + .44], size, [.89, .01, .01, 1]))
    assets = {key: {'category': model['category'], 'model': model['model'], 'scale': [1.] * 3}
              for key, model in models.items()}
    supported = []
    for key, sign in (('candidate_a', -1), ('candidate_b', 1)):
        objects.append({'type': 'DatasetObject', 'name': key, **assets[key],
                        'position': [x + .025, y + sign * .128, z + .11],
                        'orientation': [0., 0., 0., 1.], 'fixed_base': False, 'visual_only': False})
        supported.append({'name': key, 'support': deck})
    destinations = {color: 'optical_' + color for color in PADS}
    fixtures = [deck, anchor, PANEL_NAME, *destinations.values(), *rod_names.values()]
    bounds = {'kind': 'on_top', 'usable_bounds_local_m': [[-.48, -.48, -.50], [.48, .48, .50]]}
    p = {'revision': DESTINATION_REVISION, 'operation': operation, 'appearance_mode': mode,
         'initial_cue_candidate': selected, 'cue_plane_x_m': cue_x, 'cue_outer_half_yz_m': [hy, hz],
         'candidates': {key: key for key in models}, 'candidate_assets': assets,
         'mirror_key': PANEL_NAME, 'cue_bindings': rod_names,
         'anchor_key': anchor, 'table_key': deck, 'destinations': destinations, 'fixture_keys': fixtures,
         'destination_contracts': {key: bounds for key in (deck, *destinations.values())},
         'mirror_material': {'binding': PANEL_NAME, **MATERIAL},
         'scoring': {'minimum_lift_m': .05, 'stability_duration_s': .30, 'maximum_linear_speed_m_s': .03,
                     'maximum_angular_speed_rad_s': .15, 'max_sample_gap_s': .15,
                     'fixture_position_tolerance_m': .01, 'fixture_angle_tolerance_rad': .022,
                     'aperture_clearance_margin_m': .006, 'dimension_relative_tolerance': .02,
                     'minimum_assignment_gap_m': .055, 'unselected_position_tolerance_m': .025,
                     'minimum_required_motion_m': .04},
         'layout': {'scene_model': scene, 'rooms': [choice['room']], 'robot_start': start, 'objects': objects,
                    'supported_items': supported, 'synchronize_authored_poses_before_alignment': True}}
    objective = 'Use the red frame in your initial view to identify the indicated real object.'
    if spatial:
        gap = .08
        p.update(relation=response, distance_gap_m=gap)
        goal = {'selected_nearer': 'Place the indicated object at least 8 cm closer to the green reference than the other object.',
                'selected_farther': 'Place the indicated object at least 8 cm farther from the green reference than the other object.',
                'reverse_initial_distance_order': 'Swap the near and far distance order of both objects with respect to the green reference.'}
        objective += ' ' + goal[response] + ' Release the objects on the work surface.'
    elif operation == 'classify_appearance_deliver':
        objective += ' Report direct or reflected. Place the object on yellow if direct or blue if reflected.'
    else:
        objective += ' Place the indicated object on the blue pad and leave the other object in place.'
    bindings = {name: {'name': name} for name in fixtures}
    bindings.update({key: {k: row[k] for k in ('category', 'model')} | {'name': key} for key, row in assets.items()})
    base = make_base(spec, scene, choice['room'], alias, start, objective=objective,
                     success='Use the initial optical cue to complete the specified stable placement.',
                     bindings=bindings, module=MODULE, operation=operation, parameters=p,
                     defaults={'max_steps': 135}, environment='A reflective panel and red cue are mounted on the work surface.')
    return base, {'selected': selected, 'appearance': mode, 'response': response, 'anchor': anchor,
                  'other': next(key for key in models if key != selected),
                  'destination': deck if spatial else destinations['yellow' if mode == 'direct' else 'blue']}, None


def probe(session, task, choice):
    from worldleague.adapters import wia_mirror as mirror

    p = task.definition.private.evaluation.parameters
    names = {key: value.name for key, value in task.definition.private.bindings.items()}
    bound = {key: session.env.scene.object_registry('name', name) for key, name in names.items()}
    geometry = mirror.capture_initial_geometry(session, {'parameters': p, 'bindings': names}, bound)
    optics = geometry['optical_selection']
    return {'supported': bool(optics.get('accepted') and optics.get('selected_candidate') == p['initial_cue_candidate']),
            'mounted_optics': optics, 'geometry_errors': geometry['errors']}


def example(spec, outcome):
    rows = [{'action': 'inspect_initial_head_view', 'appearance': outcome['appearance']}]
    if outcome['response'] == 'deliver according to appearance mode':
        rows.append({'action': 'report_appearance', 'appearance': outcome['appearance']})
    if outcome['response'] == 'reverse_initial_distance_order':
        rows.append({'action': 'inspect_initial_distance_order', 'anchor': outcome['anchor']})
        rows.append({'action': 'rearrange_to_reverse_distance_order', 'objects': [outcome['selected'], outcome['other']],
                     'destination': outcome['destination']})
        return rows
    rows.append({'action': 'grasp_and_lift', 'object': outcome['selected']})
    rows.append({'action': 'place_and_release', 'object': outcome['selected'], 'destination': outcome['destination'],
                 'relation': outcome['response']})
    return rows
