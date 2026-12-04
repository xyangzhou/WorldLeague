"""Bind native floor cover and selection roles in furnished rooms.

Run via ``worldleague template-prepare``.
"""

import math

from .benchmark_choices import room_function
from .collection import choose
from .scene_workspace import make_base, start_pose


MODULE = 'worldleague.adapters.inventory_navigation_uncover'
FLOORS = {'floors', 'floor'}
TARGETS = ('apple', 'lemon', 'bar_soap', 'avocado')
COVERS = ('dishtowel', 'napkin', 'hand_towel', 'dinner_napkin', 'bath_towel', 'washcloth')


def choices(spec, scene, rooms, models):
    targets = _assets(models, TARGETS, 'rigid', .145)
    if not targets or not _assets(models, COVERS, 'deformable', .90):
        return
    can_pair = len({row['category'] for row in targets}) > 1
    for room, record in rooms.items():
        floors = [row for row in record.get('native_objects', ()) if row['category'] in FLOORS]
        for site in record['sites']:
            if site['kind'] != 'standing' or site['clearance_m'] < .84 or not floors:
                continue
            floor = min(floors, key=lambda row: math.dist(site['position'][:2], row['position'][:2]))
            base = {'room': room, 'standing': site['id'], 'floor': floor['name']}
            yield {**base, 'branch': 'uncover_one', 'calibration': 'single_floor_redrape',
                   'workspace': room_function(room) + ' / covered floor site'}
            for target in record['sites']:
                if target['kind'] != 'surface' or not target.get('approach_site_id'):
                    continue
                if can_pair and min(target['half_extents_m'][:2]) >= .10:
                    yield {**base, 'branch': 'uncover_select', 'destination': target['id'],
                           'calibration': 'paired_floor_redrape_with_delivery',
                           'workspace': room_function(room) + ' / covered objects and receiver'}


def _assets(models, categories, native_type, limit):
    return [row for category in categories for row in models.get(category, ())
            if row['native_type'] == native_type and max(row['dimensions_m']) <= limit]


def _bound(name, row):
    return {'name': name, 'category': row['category'], 'model': row['model']}


def build(spec, scene, rooms, choice, models, rng, alias):
    room = choice['room']
    data = rooms[room]
    by_id = {site['id']: site for site in data['sites']}
    stand = by_id[choice['standing']]
    floor = next(obj for obj in data['native_objects'] if obj['name'] == choice['floor'])
    pair = choice['branch'] == 'uncover_select'
    targets = _assets(models, TARGETS, 'rigid', .145)
    covers = _assets(models, COVERS, 'deformable', .90)
    target, cloth = choose(rng, targets), choose(rng, covers)
    counterpart = choose(rng, [row for row in targets if row['category'] != target['category']]) if pair else None
    x, y, z = stand['position']
    x += float(rng.uniform(-spec['maximum_translation_m'], spec['maximum_translation_m']))
    y += float(rng.uniform(-spec['maximum_translation_m'], spec['maximum_translation_m']))
    swap = choose(rng, [-1, 1]) if pair else 0
    heading = rng.uniform(-math.pi, math.pi)
    dx, dy = math.cos(heading), math.sin(heading)
    # Opposite sides of the traversable disk leave the floor cloth in front of the head camera.
    radius = stand['clearance_m'] - math.sqrt(2) * spec['maximum_translation_m']
    back, forward = min(.94, radius - .30), min(.86, radius - .27)
    cloth_scale = .46 / max(cloth['dimensions_m'][:2])
    if pair:
        width = max(max(target['dimensions_m'][:2]), max(counterpart['dimensions_m'][:2]))
        height = max(target['dimensions_m'][2], counterpart['dimensions_m'][2])
        cloth_scale = max(cloth_scale, (.17 + width + 2 * height + .09) / min(cloth['dimensions_m'][:2]))
        forward = min(forward, radius - .37)
    start_xy = [x - back * dx, y - back * dy]
    x, y = x + forward * dx, y + forward * dy
    centre = [x - swap * .085 * dy, y + swap * .085 * dx]
    start_site = {'position': [*start_xy, z], 'yaw_rad': heading}
    start = start_pose(start_site)
    item = _bound('covered_item', target)
    cloth_binding = _bound('sweep_cloth', cloth)
    bindings = {'item': item, 'cloth': cloth_binding, 'floor': _bound(floor['name'], floor)}
    item_names = [item['name']]
    native = []
    p = {'revision': 'inventory_floor_redrape', 'cover_revision': 'full_cover_redrape_v1',
         'item_asset': item, 'cloth_asset': cloth_binding, 'item_names': item_names,
         'cloth_name': cloth_binding['name'], 'source_item_xy': centre, 'floor_height_m': z,
         'robot_clearance_xy_m': start_xy, 'settle_steps': 180,
         'cloth_scale_multiplier': cloth_scale,
         'cloth_mass_kg': .16, 'cloth_drop_clearance_m': .035}
    objective = 'Sweep the cloth aside with your hand to expose the covered object, then pick it up and hold it steady.'
    operation = 'sweep_cloth_retrieve_item'
    if pair:
        dest = by_id[choice['destination']]
        other = _bound('covered_counterpart', counterpart)
        pad = 'uncover_receiving_pad'
        bindings.update(counterpart=other, destination={'name': pad, 'category': 'object'})
        item_names.append(other['name'])
        native.append({'type': 'DatasetObject', **other, 'position': [x + swap * .085 * dy, y - swap * .085 * dx, z + .15],
                       'orientation': [0., 0., 0., 1.], 'fixed_base': False, 'visual_only': False})
        yaw = dest['yaw_rad']
        native.append({'type': 'PrimitiveObject', 'primitive_type': 'Cube', 'name': pad,
                       'category': 'object', 'size': 1., 'scale': [.19, .19, .012],
                       'position': [*dest['position'][:2], dest['position'][2] + .006],
                       'orientation': [0., 0., math.sin(yaw / 2), math.cos(yaw / 2)],
                       'rgba': [.10, .34, .83, 1.], 'fixed_base': True, 'visual_only': False})
        name = target['category'].replace('_', ' ')
        objective = (f'Sweep the cloth aside to inspect the covered objects. Pick up the {name} and place it on '
                     'the blue receiving pad. Leave the other object where it was uncovered.')
        operation = 'uncover_select_and_deliver'
        p.update(destination_key='destination', protected_extra_keys=['counterpart'], placement_relation='on_top',
                 maximum_release_speed_m_s=.03, maximum_release_angular_speed_rad_s=.10, release_stability_steps=15,
                 receiving_support={'name': dest['parent'], 'surface_z_m': dest['position'][2]})
    p['layout'] = {'scene_model': scene, 'rooms': [room], 'robot_start': start, 'objects': native}
    base = make_base(spec, scene, room, alias, start, objective=objective,
                     success='Reveal the item before grasping it and complete the requested retrieval or delivery.',
                     bindings=bindings, module=MODULE, operation=operation, parameters=p, defaults={'max_steps': 130})
    return base, {'item': item['name'], 'cloth': cloth_binding['name'], 'destination':
                  bindings.get('destination', {}).get('name')}, None


def probe(session, task, choice):
    receipt = getattr(session, '_redesigned_cloth_cover', {})
    result = {'supported': receipt.get('accepted') is True, 'mesh_coverage': receipt.get('items', {})}
    p = task.definition.private.evaluation.parameters
    if 'receiving_support' in p:
        from worldleague.adapters.physical_structure_deformable import _array

        pad_name = task.definition.private.bindings['destination'].name
        pad = session.env.scene.object_registry('name', pad_name)
        result['receiving_pad_bounds_m'] = [_array(value).tolist() for value in pad.aabb]
    return result


def example(spec, outcome):
    rows = [{'action': 'sweep_cloth_sideways', 'object': outcome['cloth']},
            {'action': 'inspect_exposed_objects'}, {'action': 'grasp_and_lift', 'object': outcome['item']}]
    if outcome['destination']:
        rows.append({'action': 'place_and_release', 'object': outcome['item'], 'destination': outcome['destination']})
    return rows
