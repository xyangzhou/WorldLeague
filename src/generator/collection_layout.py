"""Author a development prototype for ordered pickup in a native BEHAVIOR layout.

Use author(spec, benchmark, layout) with the d1-ordered-room-pickup declaration.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from scipy.spatial.transform import Rotation

from common.io import read_catalogue

from .behavior_assets import asset_root, pickup_layout
from .collection import bind_collection, collection_objective, collection_parameters, replace_objective
from .templates import fixed_source


def _esi_source(task_id, scene_model, robot_start, start_room, *,
                task_type='ordered_room_pickup', source_room='full_scene', question=None):
    robot_heading = Rotation.from_quat(robot_start['orientation'])
    # A level camera's -Z axis looks along the robot's +X axis and its +Y axis points up.
    camera_rotation = robot_heading * Rotation.from_quat([0.5, -0.5, -0.5, 0.5])
    forward = robot_heading.apply([1.0, 0.0, 0.0])
    x, y, z = robot_start['position']
    eye = [x, y, z + 1.35]
    camera = {'position': eye, 'quaternion_xyzw': camera_rotation.as_quat().tolist(),
              'target': [value + float(direction) for value, direction in zip(eye, forward)]}
    if question is None:
        question = 'Use the WorldLeague instructions to collect objects in the furnished scene.'
    question_data = {
        'question': question, 'answer': '', 'options': [], 'task_type': task_type,
        'start_room': start_room, 'source_region': start_room, 'start_xy': [x, y],
        'initial_yaw': math.atan2(forward[1], forward[0]),
        'initial_view': {'room_instance': start_room, 'render_xy': [x, y], 'camera_pose': camera},
    }
    metadata = {'question_id': task_id, 'task_type': task_type,
                'image_paths': [], 'camera_poses': {}, 'question_data': question_data}
    return {'id': task_id, 'big_task': 'Cognitive Mapping', 'small_task': 'Long-Term Navigation',
            'runner_task': 'cognitivemap', 'scene': scene_model, 'room': source_room,
            'question': question, 'answer': '', 'answer_type': 'open', 'options_json': '[]',
            'image_paths_json': '[]', 'gt_camera_poses': [], 'metadata_json': json.dumps(metadata)}


def author(spec, benchmark, layout, pickups=None, assets=None):
    """Bind native assets to the reusable WorldLeague room-collection contract."""
    benchmark = Path(benchmark)
    root = asset_root() if assets is None else Path(assets)
    selection = pickup_layout(root, layout, spec['default_pickups'] if pickups is None else pickups,
                              spec['support_categories'])
    scene_model = selection['scene_model']
    alias = f'behavior-D1-{scene_model}'
    task_id = alias
    source_path = f'Cognitive Mapping/Long-Term Navigation/{scene_model}/full_scene/behavior_ordered_pickup.json'
    contract = next(row for row in read_catalogue(benchmark) if row['alias'] == 'T08')
    variant = spec['variant']
    task, scene = fixed_source(benchmark, contract, variant)
    row = {**contract, 'alias': alias, 'task_id': task_id, 'variant': variant,
           'task_file': f'tasks/{alias}.yaml', 'scene_file': f'scenes/{alias}.yaml',
           'release_support_edges': False, 'generator_branch': 'ordered_pickup'}
    task.update(id=task_id, scene_file=row['scene_file'])
    scene['source']['json'] = source_path
    robot_start = selection['robot_start']
    objects = []
    for index, site in enumerate(selection['sites'], start=1):
        objects.append({
            **{key: site[key] for key in ('room', 'support', 'category', 'model', 'scale', 'public_name')},
            'name': f'behavior_d1_{scene_model}_target_{index:02d}', 'role': 'target',
            'position': [*site['xy'], site['initial_z']], 'orientation': [0.0, 0.0, 0.0, 1.0],
            'pickup_xy_policy': 'preserve_authored_v1', 'support_surface_mode': 'aabb_top',
        })
    route = [item['room'] for item in objects]

    private = task['private']
    evaluation = private['evaluation']
    parameters = evaluation['parameters']
    tray = parameters['plate']['name']
    private['bindings'] = {tray: private['bindings'][tray]}
    evaluation['binding_keys'] = [tray]
    environment = f'The furnished {scene_model.replace("_", " ")} layout has native doors and open pickup surfaces.'
    task['public']['environment'] = environment
    for values in [parameters, *collection_parameters(spec, scene)]:
        values.update(targets=[], distractors=[])
        values['layout'].update(scene_model=scene_model, native_inventory=[], added_inventory=[], support_objects=[],
                                public_environment=environment)
    for patch in scene['scene']['variants'][variant]['patches']:
        if patch.get('module') == 'worldleague.adapters.wia_background':
            patch['parameters']['expected_scene'] = scene_model
    bind_collection(spec, task, scene, objects, route, robot_start)
    replace_objective(task, collection_objective(route, objects))
    source = _esi_source(task_id, scene_model, robot_start, route[0])
    return {'row': row, 'task': task, 'scene': scene, 'source': source}
