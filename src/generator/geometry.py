"""Transform object bounds and test footprints. Use worldleague generate --help."""

from itertools import combinations, product

import numpy as np


def _rotate(points, quaternion):
    quaternion = np.asarray(quaternion, dtype=float)
    quaternion = quaternion / np.linalg.norm(quaternion)
    vector, scalar = quaternion[:3], quaternion[3]
    cross = 2 * np.cross(vector, points)
    return points + scalar * cross + np.cross(vector, cross)


def _box_corners(bounds):
    return np.array(list(product(*np.asarray(bounds, dtype=float).T)))


def _rotated_bounds(bounds, quaternion):
    points = _rotate(_box_corners(bounds), quaternion)
    return np.array([points.min(axis=0), points.max(axis=0)])


def _disjoint_xy(boxes, gap=0.):
    return all(np.any(np.maximum(first[0, :2] - second[1, :2], second[0, :2] - first[1, :2]) >= gap)
               for first, second in combinations(boxes, 2))
