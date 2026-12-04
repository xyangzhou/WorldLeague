"""Bind dimensional and physical templates to installed BEHAVIOR inventories.

Use through ``worldleague template-prepare`` or call ``choices``
and ``build`` with the generated room and pickup inventories.
"""

from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .behavior_assets import asset_root
from .benchmark_choices import room_function, support_arrangement, surface
from .geometry import _rotated_bounds
from .scene_workspace import make_base, start_pose, world_half_xy


ACTIVE_LAYOUT = 'worldleague.adapters.active_layout'
STACK_ORDERED = 'worldleague.adapters.action_order'
STACK_FREE = 'worldleague.adapters.physical_dynamics_stacking_stability'
INSIDE = 'worldleague.adapters.perceptual_grounding_material_transparency'
HOME_FIT = 'worldleague.adapters.wia_household_fit'
PARTIAL_FIT = 'worldleague.adapters.rigid_partial_insertion'
TRAY = 'worldleague.adapters.inventory_dynamics_tray'
BRANCHES = {
    'd3-tilt-into-cubby': ('tip_into_low_cubby',),
    'd3-insert-edge-on': ('turn_edge_on_into_rack',),
    'd3-sort-by-dimension': ('length_ranking', 'height_ranking'),
    'd3-verify-container-contents': ('verify_inside',),
    'd3-match-smallest-fitting-container': ('best_fit', 'best_fit_shared'),
    'd3-arrange-objects-on-tray': ('tray_equilateral', 'tray_isosceles', 'tray_collinear', 'tray_separated', 'tray_touching'),
    'd4-stack-in-order': ('ordered_stack',),
    'd4-build-stable-stack': ('free_stack',),
    'd4-compare-ramp-trials': ('deliver_fastest_successful_trial', 'sort_by_trial_retention'),
}
IDENTITY = [0., 0., 0., 1.]
STACK_FAMILIES = ('hardback', 'notebook', 'chopping_board', 'whetstone', 'cutting_board', 'shoe_box', 'textbook')
BOARD_FAMILIES = ('clipboard', 'chopping_board', 'cutting_board', 'hardback', 'notebook', 'textbook')
OPEN_VESSELS = ('hingeless_jar', 'bowl', 'mug', 'beaker', 'jug', 'water_glass', 'pencil_holder')
CONTENTS = ('almond', 'marble', 'dice', 'pebble', 'cherry', 'bead', 'golf_ball', 'walnut', 'chestnut',
            'orange', 'apple', 'plum', 'apricot', 'tennis_ball', 'softball', 'pear', 'kiwi', 'potato')
TRAY_FAMILIES = ('bar_soap', 'gift_box', 'salt_shaker', 'can_of_soda', 'notebook', 'hardback', 'shoe_box',
                 'blackboard_eraser', 'soap_dish', 'marker', 'clipboard', 'box_of_cereal')
RANK_FAMILIES = ('water_glass', 'water_bottle', 'salt_shaker', 'pepper_shaker', 'bottle_of_shampoo')
WORK_SURFACE_WORDS = {'bar', 'bench', 'bookcase', 'cabinet', 'cart', 'counter', 'countertop',
                      'desk', 'nightstand', 'stand', 'shelf', 'table', 'taboret', 'worktop'}


def _rigid(models, families):
    return [row for family in families for row in models.get(family, ())
            if row['native_type'] == 'rigid' and row.get('dimensions_m') and min(row['dimensions_m']) > 0
            and 'joint' not in row.get('meta_links', ())]


def _cartons(models):
    families = [key for key in models if key.startswith(('box_of_', 'carton_of_'))]
    return [row for row in _rigid(models, families) if .12 <= row['dimensions_m'][2] <= .32
            and row['dimensions_m'][2] > max(row['dimensions_m'][:2]) * 1.18]


def cache_model_geometry(directory):
    """Measure reusable model geometry during offline inventory construction."""
    from common.io import write_json
    from common.geometry import height_on_triangles
    from .site_geometry import _inscribed_guide_box, _planes, _read_model

    directory = Path(directory)
    models = defaultdict(list)
    for row in json.loads((directory / 'pickup-candidates.json').read_text())['models']:
        models[row['category']].append(row)
    families = set(STACK_FAMILIES + BOARD_FAMILIES + OPEN_VESSELS + CONTENTS + TRAY_FAMILIES + RANK_FAMILIES + ('tray',))
    records = {f'{row["category"]}/{row["model"]}': row
               for row in [*_rigid(models, sorted(families)), *_cartons(models)]}
    asset_directory = asset_root()
    destination = directory / 'dynamics-geometry.json'
    existing = json.loads(destination.read_text())['models'] if destination.is_file() else {}
    output = {}
    for identity, row in records.items():
        if identity in existing:
            output[identity] = existing[identity]
            continue
        native = _read_model(asset_directory, row['category'], row['model'], False)
        if native is None or not native.collision:
            continue
        guides = []
        for mesh, guide_type in native.guides:
            measured = _inscribed_guide_box(mesh)
            if measured is None:
                continue
            centre, half = measured
            floors = []
            for _, triangles in _planes(native.collision):
                hit, heights = height_on_triangles(triangles, centre[:2])
                floors.extend(z for z in heights[hit] if mesh.low[2] - .05 <= z <= mesh.low[2] + .018)
            if not floors:
                continue
            support = min(floors, key=lambda z: abs(z - mesh.low[2]))
            guides.append({'position': centre.tolist(), 'half_extents_m': half.tolist(),
                           'bottom_z_m': float(support), 'guide_type': guide_type})
        output[identity] = {
            'collision_bounds_m': [np.min([mesh.low for mesh in native.collision], axis=0).tolist(),
                                   np.max([mesh.high for mesh in native.collision], axis=0).tolist()],
            'interiors': guides, 'movable_joints': sum(joint.kind != 'fixed' for joint in native.joints),
        }
    write_json(destination, {'schema_version': 1, 'models': output})
    return destination


def _asset(row, scale=1.):
    scale = np.broadcast_to(scale, (3,)).copy()
    bounds = row.get('collision_bounds_m')
    if bounds is None:
        bounds = np.asarray(row['dimensions_m']) * np.array([[-.5], [.5]])
    return {'category': row['category'], 'model': row['model'], 'scale': scale.tolist(),
            'bounds': np.asarray(bounds) * scale, 'interiors': row.get('interiors', [])}


def _identity(asset):
    return {key: asset[key] for key in ('category', 'model', 'scale')}


def _config_object(name, asset, position, quat=IDENTITY, *, fixed=False):
    return {'type': 'DatasetObject', 'name': name, **_identity(asset), 'position': np.asarray(position, float).tolist(),
            'orientation': np.asarray(quat, float).tolist(), 'fixed_base': fixed, 'visual_only': False}


def _cube(name, position, size, rgba, *, quat=IDENTITY, fixed=True):
    return {'type': 'PrimitiveObject', 'primitive_type': 'Cube', 'name': name, 'category': 'object',
            'size': 1., 'scale': np.asarray(size, dtype=float).tolist(), 'position': np.asarray(position, dtype=float).tolist(),
            'orientation': list(quat), 'fixed_base': fixed, 'visual_only': False, 'rgba': list(rgba)}


def _bound(row):
    binding = {'name': row['name'], 'category': row['category']}
    if row.get('model'):
        binding['model'] = row['model']
    return binding


def _surface_binding(site):
    return {'name': site['parent'], 'category': site['category'], 'model': site['model']}


def _supported(name, support, *, local=True):
    value = {'name': name, 'support': support}
    if local:
        value['support_surface_mode'] = 'local_raycast'
    return value


def _on_box(asset, xy, z, quat=IDENTITY):
    box = _rotated_bounds(asset['bounds'], quat)
    return (np.r_[np.asarray(xy) - box.mean(axis=0)[:2], z - box[0, 2] + .004]).tolist()


def _placement(name, asset, xy, site, quat=IDENTITY):
    return _config_object(name, asset, _on_box(asset, xy, site['support_z_m'], quat), quat)


def _patches(scene, room, start, objects, supported, *, extra=(), synchronize=True):
    layout = {'scene_model': scene, 'rooms': [room], 'robot_start': start, 'objects': objects,
              'supported_items': supported, 'synchronize_authored_poses_before_alignment': synchronize}
    setup = {'layout': layout, 'revision': 'measured_inventory_layout'}
    return [{'operation': 'category_initialization', 'module': ACTIVE_LAYOUT, 'phase': phase,
             'parameters': setup} for phase in ('before_construction', 'after_postprocessing')] + list(extra)


def _additions(scene, room, alias, start, spec, objective, success, bindings, module, operation, params,
               objects, supported, *, extra=(), constraints=(), environment=None, binding_keys=None):
    params = {**params, 'room': room}
    return make_base(spec, scene, room, alias, start, objective=objective, success=success,
                     bindings=bindings, module=module, operation=operation, parameters=params,
                     patches=_patches(scene, room, start, objects, supported, extra=extra),
                     constraints=constraints, environment=environment, binding_keys=binding_keys)


def _usable_surface(site):
    return (site['kind'] == 'surface' and site.get('approach_site_id') and
            .24 <= site['position'][2] <= 1.36 and bool(set(site['category'].split('_')) & WORK_SURFACE_WORDS))


def _site_index(room):
    return {row['id']: row for row in room['sites']}


def _surface_sites(rooms):
    for room, details in rooms.items():
        for site in details['sites']:
            if _usable_surface(site):
                yield room, site


def _axis_box(site):
    xy = np.asarray(site['position'][:2])
    half = np.asarray(world_half_xy(site))
    return np.array([xy - half, xy + half])


def _stack_pool(models):
    return [row for row in _rigid(models, STACK_FAMILIES)
            if .11 <= max(row['dimensions_m'][:2]) <= .32
            and .06 <= min(row['dimensions_m'][:2]) <= .24 and .009 <= row['dimensions_m'][2] <= .075]


def _stack_choices(spec, scene, rooms, models):
    pool = _stack_pool(models)
    branch = BRANCHES[spec['id']][0]
    if len(pool) < 3:
        return
    roles = ('base', 'middle', 'top') if branch == 'ordered_stack' else ('object_0', 'object_1', 'object_2')
    for room, site in _surface_sites(rooms):
        extent = 2 * np.asarray(site['half_extents_m'][:2])
        if (extent.max() < .44 or extent.min() < .15
                or (site.get('headroom_m') is not None and site['headroom_m'] < .19)):
            continue
        arrangement = support_arrangement(dict.fromkeys(roles, site['parent']),
                                          {site['parent']: {'category': site['category']}})
        yield {'room': room, 'site': site['id'], 'branch': branch,
               'workspace': room_function(room) + ' / ' + arrangement}


def _stack_assets(models, available, rng, *, ordered):
    pool = _stack_pool(models)
    if len(pool) < 3:
        return None
    by_category = defaultdict(list)
    for row in pool:
        by_category[row['category']].append(row)
    for _ in range(28):
        if ordered:
            if len(by_category) < 3:
                return None
            categories = rng.choice(list(by_category), size=3, replace=False)
            records = [pool[int(rng.integers(len(pool)))] for pool in (by_category[key] for key in categories)]
        else:
            records = [pool[i] for i in rng.choice(len(pool), size=3, replace=False)]
        assets = [_asset(record) for record in records]
        # Set the supplied order by real projected footprints so each next
        # object has a smaller support footprint than the one under it.
        assets.sort(key=lambda asset: np.prod(np.ptp(asset['bounds'], axis=0)[:2]), reverse=True)
        dimensions = np.array([np.ptp(asset['bounds'], axis=0) for asset in assets])
        if (np.all(np.diff(dimensions[:, :2], axis=0) <= .006)
                and dimensions[:, 0].sum() + .075 < available[0]
                and dimensions[:, 1].max() + .02 < available[1]):
            return assets
    return None


def _stack(spec, scene, room, site, start, choice, models, rng, alias):
    ordered = choice['branch'] == 'ordered_stack'
    roles = ('base', 'middle', 'top') if ordered else ('object_0', 'object_1', 'object_2')
    span = 2 * np.asarray(site['half_extents_m'][:2])
    cross = span[1] > span[0]
    axis_yaw = site['yaw_rad'] + (math.pi / 2 if cross else 0.)
    assets = _stack_assets(models, np.sort(span)[::-1], rng, ordered=ordered)
    if assets is None:
        return None, {}, 'starting_support_footprint'
    offsets = np.array([np.ptp(asset['bounds'], axis=0)[0] for asset in assets])
    gap = .022
    row_lengths = offsets + gap
    centers = np.empty_like(row_lengths)
    world_axis = np.array([math.cos(axis_yaw), math.sin(axis_yaw)])
    lateral = np.array([-world_axis[1], world_axis[0]])
    q = Rotation.from_rotvec([0., 0., axis_yaw]).as_quat().tolist()
    placement_index = rng.permutation(3)
    row_positions = np.cumsum(row_lengths[placement_index]) - row_lengths[placement_index] / 2 - row_lengths.sum() / 2
    centers[placement_index] = row_positions
    shift = float(rng.uniform(-1., 1.) * min(.025, (span.max() - row_lengths.sum()) / 3))
    center = np.asarray(site['position'][:2]) + np.clip(rng.uniform(-.018, .018),
        -(span.min() - max(np.ptp(asset['bounds'], axis=0)[1] for asset in assets)) / 4,
        (span.min() - max(np.ptp(asset['bounds'], axis=0)[1] for asset in assets)) / 4) * lateral
    names = [f'wl_stack_{role}' for role in roles]
    objects = [_placement(name, asset, center + (offset + shift) * world_axis, site, q)
               for name, asset, offset in zip(names, assets, centers)]
    bindings = {role: _bound(obj) for role, obj in zip(roles, objects)}
    params = {'original_objects': {role: _identity(asset) for role, asset in zip(roles, assets)},
              'manipulation_revision': 'final_state_v1'}
    if ordered:
        module, operation = STACK_ORDERED, 'ordered_grasp_lift_stack'
        params.update(base_keys=['base'], middle_key='middle', top_keys=['top'], minimum_lift_m=.05,
                      maximum_linear_speed_m_s=.02, maximum_angular_speed_rad_s=.1,
                      minimum_stability_duration_s=1.)
        labels = ['the ' + asset['category'].replace('_', ' ') for asset in assets]
        objective = f'Build a stack with {labels[0]} at the bottom, {labels[1]} in the middle, and {labels[2]} at the top.'
        success = 'Release the three objects in the specified support order and leave the stack stable.'
    else:
        module, operation = STACK_FREE, 'build_released_three_object_stack'
        bindings['floor'] = _surface_binding(site)
        params['legacy_accepted_category_orders'] = []
        objective = 'Build a single upright tower from the three objects laid out together. Choose a stable order.'
        success = 'All three objects form one upright tower on their starting surface and remain stable after release.'
    base = _additions(scene, room, alias, start, spec, objective, success, bindings, module, operation, params,
                      objects, [_supported(name, site['parent']) for name in names])
    realized = {'names': names, 'roles': list(roles), 'surface': site['parent'],
                'positions': [obj['position'] for obj in objects]}
    return base, realized, None


def _visit_stack(session, task, choice):
    from omnigibson.object_states import OnTop, Touching
    from worldleague.tasks.interaction_setup import array

    bound = task.definition.private.bindings
    roles = ('base', 'middle', 'top') if choice['branch'] == 'ordered_stack' else ('object_0', 'object_1', 'object_2')
    objects = [session.env.scene.object_registry('name', bound[key].name) for key in roles]
    layout = next(patch.parameters['layout'] for patch in task.definition.scene.variants[task.variant].patches
                  if patch.operation == 'category_initialization' and patch.module == ACTIVE_LAYOUT)
    support = session.env.scene.object_registry('name', layout['supported_items'][0]['support'])
    readings = {obj.name: {'touching': bool(obj.states[Touching].get_value(support)),
                           'on_top': bool(obj.states[OnTop].get_value(support)),
                           'linear_speed_m_s': float(np.linalg.norm(array(obj.get_linear_velocity())))}
                for obj in objects}
    return {'supported': all(row['touching'] and row['on_top'] and row['linear_speed_m_s'] < .02
                             for row in readings.values()), 'support': support.name, 'placements': readings}


def _stack_example(params):
    first, second, third = params['names']
    return [{'action': 'find_objects', 'objects': params['names']},
            {'action': 'release_onto', 'object': second, 'support': first},
            {'action': 'release_onto', 'object': third, 'support': second},
            {'action': 'withdraw_and_observe_stability'}, {'action': 'done'}]


def choices(spec, scene_name, rooms, models):
    if spec['recipe'] == 'stack':
        yield from _stack_choices(spec, scene_name, rooms, models)
        return
    if spec['recipe'] == 'ramp_comparison':
        from . import ramp
        yield from ramp.choices(spec, scene_name, rooms, models)
        return
    from . import dynamics_geometry
    yield from dynamics_geometry.choices(spec, scene_name, rooms, models)


def build(spec, scene_name, rooms, choice, models, rng, alias):
    if spec['recipe'] == 'ramp_comparison':
        from . import ramp
        return ramp.build(spec, scene_name, rooms, choice, models, rng, alias)
    room = choice['room']
    sites = _site_index(rooms[room])
    site = sites[choice['site']]
    start = start_pose(sites[site['approach_site_id']])
    if spec['recipe'] == 'stack':
        return _stack(spec, scene_name, room, site, start, choice, models, rng, alias)
    from . import dynamics_geometry
    return dynamics_geometry.build(spec, scene_name, room, site, sites, start, choice, models, rng, alias)


def example(spec, choice, params):
    if spec['recipe'] == 'stack':
        return _stack_example(params)
    if spec['recipe'] == 'ramp_comparison':
        from . import ramp
        return ramp.example(spec, choice, params)
    from . import dynamics_geometry
    return dynamics_geometry.example(spec, choice, params)


def probe(session, task, choice):
    if choice['branch'] in ('ordered_stack', 'free_stack'):
        return _visit_stack(session, task, choice)
    if choice['branch'] in BRANCHES['d4-compare-ramp-trials']:
        from . import ramp
        return ramp.probe(session, task, choice)
    from . import dynamics_geometry
    return dynamics_geometry.probe(session, task, choice)
