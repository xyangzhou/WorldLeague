"""Align the authored mirror cue to the selected target in the mounted camera.

Run through ``worldleague scene`` with a d2-interpret-mirror-cues definition.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from . import wia_mirror as mirror
from .interactiveworld_candidates import _set


configure_scene = mirror.configure_scene
postprocess_joint_world = mirror.postprocess_joint_world
create_evaluator = mirror.create_evaluator


def initialize_scene(session, parameters):
    setup = mirror.initialize_scene(session, parameters)
    lookup = session.env.scene.object_registry
    # Category initialization runs before the session picks its default RGB
    # camera. Resolve the native head mount from configured roles or names.
    cameras = session.robot.sensors
    name = getattr(session, 'robot_camera_registry', {}).get('agentview_rgb') or getattr(session, 'camera_name', None)
    if name is None:
        name = next(key for key, sensor in cameras.items() if 'rgb' in sensor.modalities
                    and any(part in key.lower() for part in ('head', 'eyes')))
    camera = cameras[name]
    eye = mirror.native.array(camera.get_position_orientation()[0])
    targets = {key: np.asarray(mirror._target_geometry(lookup('name', obj), parameters, key)['vertices_m']).mean(axis=0)
               for key, obj in parameters['candidates'].items()}
    panel_geometry = mirror.native._geometry(lookup('name', mirror.PANEL_NAME))
    panel_x = float(np.asarray(panel_geometry['vertices_m'])[:, 0].min())
    if parameters['appearance_mode'] == 'reflected':
        for target in targets.values():
            target[0] = 2 * panel_x - target[0]
    # Centre both candidate rays in the mounted view independently of which
    # one the cue identifies. Retain the camera's physical mount position.
    forward = np.mean(list(targets.values()), axis=0) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    orientation = Rotation.from_matrix(np.stack((right, up, -forward), axis=1)).as_quat().tolist()
    camera.set_position_orientation(orientation=orientation, frame='world')
    target = targets[parameters['initial_cue_candidate']]
    x = parameters['cue_plane_x_m']
    ray = target - eye
    fraction = (x - eye[0]) / ray[0]
    if not 0 < fraction < 1:
        setup['cue_alignment'] = {'accepted': False, 'reason': 'cue_plane_outside_initial_view_ray'}
        return setup
    centre = eye + fraction * ray
    hy, hz = parameters['cue_outer_half_yz_m']
    for side, offset in {'lower_side': [0, -hy, 0], 'upper_side': [0, hy, 0],
                         'floor': [0, 0, -hz], 'roof': [0, 0, hz]}.items():
        obj = lookup('name', parameters['cue_bindings'][side])
        _set(obj, (centre + offset).tolist())
    session.pipeline.og.sim.step()
    setup['cue_alignment'] = {'accepted': True, 'position': centre.tolist()}
    return setup
