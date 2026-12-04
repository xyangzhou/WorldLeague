"""Score arrangements on an installed movable tray using its actual inner floor.

Use through a generated category task from ``worldleague template-prepare``.
"""

from copy import deepcopy
import math

import numpy as np
from scipy.spatial.transform import Rotation

from worldleague.adapters import wia_spatial_tray as native
from common.geometry import height_on_triangles
from worldleague.tasks.interaction_setup import array


def measure_inner_surface(tray, proposal, tolerance):
    """Locate the authored guide above a real tray collision face."""
    position, quaternion = (array(value) for value in tray.get_position_orientation())
    centre = np.array(proposal['guide_centre_local_m'], float)
    half = np.array(proposal['guide_half_xy_m'], float)
    expected = proposal['guide_floor_local_z_m']
    rotation = Rotation.from_quat(quaternion)
    heights = []
    for link in tray.links.values():
        if link.is_meta_link:
            continue
        for mesh in link.collision_meshes.values():
            if not mesh.collision_enabled:
                continue
            world = array(mesh.transform_local_points_to_world(mesh.points))
            triangles = rotation.inv().apply(world - position)[array(mesh.faces).astype(int)]
            hits, z = height_on_triangles(triangles, centre[:2])
            heights.extend(z[hits])
    floor = min(heights, key=lambda z: abs(z - expected)) if heights else None
    if floor is None or abs(floor - expected) > tolerance:
        return {'available': False, 'reason': 'No native collision surface at the measured tray guide floor.'}
    centre[2] = floor
    world = position + rotation.apply(centre)
    yaw = math.atan2(*rotation.as_matrix()[[1, 0], 0])
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    a, b = (half if c >= s else half[::-1])
    factor = min(half[0] / (c * a + s * b), half[1] / (s * a + c * b))
    extent = np.array([a, b]) * factor
    return {'available': True, 'world_xy_m': [(world[:2] - extent).tolist(), (world[:2] + extent).tolist()],
            'floor_world_z_m': float(world[2]), 'floor_local_z_m': float(floor)}


class InventoryTrayEvaluator(native.SpatialTrayEvaluator):
    def _sample(self, baseline=None):
        sample = native._measure(self.session, self.controller, self.config, self.bound, baseline)
        sample['tray_inner_floor'] = self.inner_surface
        deck = sample['fixtures'].get(self.p['tray']['deck_key'])
        reference = (baseline or sample)['fixtures'].get(self.p['tray']['deck_key'])
        if self.inner_surface['available'] and deck and reference:
            box = np.array(self.inner_surface['world_xy_m'])
            sample['tray_valid'] = bool(np.all(box[0] >= np.asarray(reference['aabb_min'])[:2]) and
                                        np.all(box[1] <= np.asarray(reference['aabb_max'])[:2]))
        else:
            sample['tray_valid'] = None
        return sample

    def begin_episode(self, observation):
        if self.scorer is not None:
            raise RuntimeError('The spatial-tray episode has already begun.')
        self.p = self.config['parameters']
        tray = self.p['tray']
        self.inner_surface = measure_inner_surface(self.bound[tray['deck_key']], tray,
                                                  self.p['scoring']['deck_height_tolerance_m'])
        if self.inner_surface['available']:
            tray['deck_top_world_z_m'] = self.inner_surface['floor_world_z_m']
            tray['usable_world_xy_m'] = self.inner_surface['world_xy_m']
        self.initial = self._sample()
        self.last_sample = deepcopy(self.initial)
        self.scorer = native.SpatialTrayProgress(self.p)
        self.scorer.begin(self.initial)
        return self.record(observation)

    def sample_step(self):
        if self.scorer is not None:
            self.last_sample = self._sample(self.initial)
            self.scorer.update(self.last_sample)


def create_evaluator(session, controller, config, output):
    return InventoryTrayEvaluator(session, controller, config, output)
