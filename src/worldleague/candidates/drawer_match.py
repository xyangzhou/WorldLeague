"""Initialize and score a marked drawer. Run through worldleague scene or template-fixture."""
from __future__ import annotations

from copy import deepcopy

import numpy as np

from common.scene_assets import DRAWER_COLORS as COLORS, DRAWER_PROTOTYPE as PROTOTYPE

from .high import _bounds, _cost, _first_placement, _number, _observed_before, _stable


BRANCH = 'drawer_mark_match'
STORAGE = 'drawer_storage'
DELIVERY = 'receiving_bin'


def _array(value):
    return np.asarray(value.detach().cpu().numpy() if hasattr(value, 'detach') else value, dtype=float)


def _object(session, name):
    return session.env.scene.object_registry('name', name)


def _aabb(obj):
    return np.stack([_array(value) for value in obj.aabb])


def _hardware(session, parameters):
    from omnigibson.utils.constants import JointType

    drawer = parameters['drawer']
    cabinet = _object(session, drawer['cabinet'])
    joint = cabinet.joints[drawer['joint']]
    if joint.joint_type != JointType.JOINT_PRISMATIC:
        raise ValueError(f"{drawer['joint']} is not a native prismatic drawer joint")
    link = next(link for link in cabinet.links.values() if link.prim_path == joint.body1)
    floor = next(mesh for mesh in link.collision_meshes.values()
                 if mesh.prim_path.rsplit('/', 1)[-1] == drawer['floor_mesh'])
    return cabinet, joint, floor


def _region(bounds, support):
    low, high = _array(bounds)
    floor = float(high[2])
    return {'aabb': [[*low[:2], floor], [*high[:2], floor]], 'support': support, 'support_z': floor}


def _storage(session, parameters):
    cabinet, joint, floor = _hardware(session, parameters)
    return _region(_aabb(floor), cabinet.name), joint


def configure_scene(config, parameters):
    from worldleague.adapters.active_layout import configure_scene as configure_layout

    objects = deepcopy(parameters['layout']['objects'])
    for item in objects:
        if item['name'] in parameters['contract']['candidates']:
            size_field = 'bounding_box' if item['type'] == 'DatasetObject' else 'scale'
            item[size_field] = list(parameters['condition']['candidate_size_m'])
    layout = {**parameters['layout'], 'objects': objects}
    return configure_layout(config, {'layout': layout, 'revision': BRANCH})


def _place(obj, xy, surface):
    from worldleague.adapters.interactiveworld_candidates import _set

    position = _array(obj.get_position_orientation()[0])
    low, high = _aabb(obj)
    position[:2] += xy - (low[:2] + high[:2]) / 2
    position[2] += surface + .002 - low[2]
    _set(obj, position.tolist())


def _swatch(sim, obj, position, size, mark):
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    path = str(obj.root_link.prim_path) + '/drawer_reference_mark'
    cube = UsdGeom.Cube.Define(sim.stage, path)
    cube.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(cube)
    matrix = UsdGeom.Xformable(obj.root_link.prim).ComputeLocalToWorldTransform(0)
    point = matrix.GetInverse().Transform(Gf.Vec3d(*map(float, position)))
    xform.AddTranslateOp().Set(point)
    parent_scale = np.linalg.norm(np.asarray(matrix)[:3, :3], axis=1)
    xform.AddScaleOp().Set(Gf.Vec3f(*map(float, np.asarray(size) / parent_scale)))
    color = Gf.Vec3f(*COLORS[mark])
    cube.CreateDisplayColorAttr([color])
    material = UsdShade.Material.Define(sim.stage, path + '/Material')
    shader = UsdShade.Shader.Define(sim.stage, path + '/Shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(color)
    shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(color)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
    return {'prim_path': path, 'color': mark, 'size_m': list(size)}


def initialize_scene(session, parameters):
    from omnigibson import sim
    from worldleague.adapters.active_layout import _support_ray_surface

    if not getattr(session, '_category_initialization_active', False):
        raise RuntimeError('Drawer placement is initialization-only.')
    contract, condition = parameters['contract'], parameters['condition']
    cabinet, joint, floor = _hardware(session, parameters)
    joint.set_pos(joint.get_state()[0].new_tensor([joint.lower_limit]), drive=False)
    sim.step()
    storage = _region(_aabb(floor), cabinet.name)
    center = _array(storage['aabb'])[:, :2].mean(axis=0)
    placements = {}
    for name, offset in zip(condition['slot_order'], condition['slot_offsets_xy_m']):
        xy = center + _array(offset)
        _place(_object(session, name), xy, storage['support_z'])
        placements[name] = {'support': cabinet.name, 'center_xy': xy.tolist()}

    bin_spec = parameters['bin']
    bin_obj = _object(session, contract['bin_marker'])
    support = _object(session, bin_spec['support'])
    xy = _array(bin_spec['support_xy'])
    top = float(_array(support.aabb[1])[2])
    surface = _support_ray_surface(bin_obj, support, [*xy, top + .12], [*xy, top - .15], 'receiving_bin_support')
    _place(bin_obj, xy, surface['surface_z_m'])
    sim.step()
    low, high = _aabb(bin_obj)
    interior = _support_ray_surface(bin_obj, bin_obj, [*xy, float(high[2] + .08)],
                                    [*xy, float(low[2] - .03)], 'receiving_bin_floor')
    half = _array(bin_spec['inner_half_xy_m'])
    z = interior['surface_z_m']
    delivery = {'aabb': [[*(xy - half), z], [*(xy + half), z]], 'support': bin_obj.name, 'support_z': z}
    placements[bin_obj.name] = {'support': support.name, 'center_xy': xy.tolist()}
    for _ in range(35):
        sim.step()

    marks = {}
    for name in contract['candidates']:
        obj = _object(session, name)
        lower, upper = _aabb(obj)
        cx, cy = (lower + upper)[:2] / 2
        extent = upper - lower
        size = [min(.059, .68 * extent[0]), min(.05, .8 * extent[1]), .002]
        marks[name] = _swatch(sim, obj, [cx, cy, upper[2] + .001], size, condition['marks'][name])
    # The sample is attached to the bin and sits just above its rear lip.
    mx, my = xy + _array(bin_spec['swatch_offset_xy_m'])
    marks[bin_obj.name] = _swatch(sim, bin_obj, [mx, my, high[2] + .001], [.085, .052, .002], condition['bin_mark'])
    for sensor in session.robot.sensors.values():
        if 'rgb' in sensor.modalities and 'seg_instance' not in sensor.modalities:
            sensor.add_modality('seg_instance')

    storage, _ = _storage(session, parameters)
    session.candidate_state = {'parameters': deepcopy(parameters), 'regions': {STORAGE: storage, DELIVERY: delivery},
                               'placements': placements, 'slots': [], 'events': [], 'observed': []}
    receipt = {'object_markers': marks, 'drawer_joint': joint.prim_path, 'drawer_floor': floor.prim_path,
               'closed_limit_m': float(joint.lower_limit), 'open_limit_m': float(joint.upper_limit)}
    session.candidate_initialization_receipt = receipt
    return receipt


def add_measurement(session, parameters, frame):
    """Update the storage region in the frame of the moving native drawer."""
    storage, joint = _storage(session, parameters)
    frame['regions'][STORAGE] = storage
    position = float(_array(joint.get_state()[0])[0])
    travel = float(joint.upper_limit - joint.lower_limit)
    frame['drawer'] = {'position_m': position, 'travel_m': travel,
                       'closed': bool(position <= joint.lower_limit + .015),
                       'open_for_inspection': bool(position >= joint.lower_limit + max(.10, .45 * travel))}


def _in_storage(frame, name):
    bounds = _bounds(frame.get('objects', {}).get(name, {}).get('aabb'))
    storage = _bounds(frame.get('regions', {}).get(STORAGE, {}).get('aabb'))
    return bool(bounds and storage
                and all(storage[0][axis] <= bounds[0][axis] <= bounds[1][axis] <= storage[1][axis] for axis in (0, 1))
                and abs(bounds[0][2] - storage[0][2]) < .025)


def observed_tags(frame, per_view, contract):
    """Accept visible authored swatches from synchronized mounted RGB evidence."""
    tags = []
    for name in (*contract['candidates'], contract['bin_marker']):
        if name in contract['candidates'] and not (frame['drawer']['open_for_inspection'] and _in_storage(frame, name)):
            continue
        for view in per_view.values():
            row = view.get('evidence', {}).get(name, {})
            if row.get('visible') and row.get('authored_marker_color_test', {}).get('marker_visible'):
                tags.append(f'drawer_mark:{name}')
                break
    return tags


def evaluate(prototype, contract, frame, history):
    """Require observed marks, stable delivery of the match and storage of its counterpart."""
    frames = [*history, frame]
    selected = contract['selected']
    other = next(name for name in contract['candidates'] if name != selected)
    times = [_number(sample.get('time_s')) for sample in frames]
    timeline = None not in times and all(a < b for a, b in zip(times, times[1:]))
    checks = {'timeline_measured': True if timeline else None}
    if timeline:
        first_delivery = _first_placement(frames, [selected], DELIVERY)
        checks.update({
            'drawer_initially_closed': frames[0].get('drawer', {}).get('closed'),
            'matching_item_delivered': _stable(frames, selected, DELIVERY),
            'counterpart_in_storage': _stable(frames, other, STORAGE),
            'bin_mark_seen_before_delivery': _observed_before(
                frames, f"drawer_mark:{contract['bin_marker']}", first_delivery),
            'candidate_marks_seen_in_open_drawer': all(_observed_before(frames, f'drawer_mark:{name}', first_delivery)
                                                       is True for name in contract['candidates']),
        })
    return {'schema': 'worldleague.drawer_match_evaluation.v1', 'prototype': prototype, 'checks': checks,
            'evaluation_validity': 'unavailable' if None in checks.values() else 'complete',
            'task_success': all(value is True for value in checks.values()), 'action_cost': _cost(frames),
            'reasons': [name for name, value in checks.items() if value is not True]}


def fixture_facts(session, task):
    """Record named development geometry for the supported closed drawer fit."""
    parameters = task.definition.private.evaluation.parameters
    storage, _ = _storage(session, parameters)
    state = session.candidate_state
    names = parameters['contract']['candidates']
    frame = {'objects': {name: {'aabb': _aabb(_object(session, name)).tolist()} for name in names}, 'regions': {}}
    add_measurement(session, parameters, frame)
    return {'storage': storage, 'delivery': deepcopy(state['regions'][DELIVERY]),
            'initial_joint': frame['drawer'], 'start_items_in_storage': {name: _in_storage(frame, name) for name in names},
            'marks': deepcopy(session.candidate_initialization_receipt['object_markers'])}
