"""Compute base-footprint routes for M3 placement during worldleague scene initialization."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import product

import numpy as np

class AuditUnavailable(RuntimeError):
    """Required measured geometry or a CPU dependency is unavailable."""


@dataclass(frozen=True)
class NavigationOptions:
    grid_resolution_m: float = .06
    max_grid_cells: int = 250000
    collision_margin_m: float = .006


def _box(value):
    result = np.asarray(value, dtype=float)
    if (result.shape != (2, 3) or not np.isfinite(result).all()
            or np.any(result[0] > result[1])):
        raise AuditUnavailable("A finite, ordered world AABB is required for every actor.")
    return result


def _corners(box):
    return np.asarray(list(product(*zip(box[0], box[1]))))


def transform_points(points, transform):
    """Apply a column-vector rigid transform to row-vector xyz points."""
    return np.asarray(points) @ transform[:3, :3].T + transform[:3, 3]


class BaseFootprint:
    def __init__(self, row):
        from worldharness.core.camera_geometry import pose_matrix
        self.position = np.asarray(row["position"], float)
        self.initial_pose = pose_matrix(self.position, row["orientation"])
        if abs(self.initial_pose[2, 2] - 1) > 1e-4:
            raise AuditUnavailable("Planar stance screening requires an upright measured robot root.")
        self.base_box = _box(row["base_aabb"])
        self.base_world_vertices = row["base_world_vertices"]


def _convex_hull_2d(points):
    points = sorted(set(map(tuple, np.asarray(points, float))))
    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    lower, upper = [], []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    for point in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1])


def polygon_aabb_intersections(polygon, boxes, inflation=0.):
    """Conservative closed SAT intersections with inflated obstacle XY AABBs."""
    polygon, boxes = np.asarray(polygon, float), np.asarray(boxes, float).reshape(-1, 2, 2)
    if not len(boxes):
        return np.zeros(0, dtype=bool)
    center = boxes.mean(axis=1)
    extent = (boxes[:, 1] - boxes[:, 0]) / 2 + inflation
    edges = np.roll(polygon, -1, axis=0) - polygon
    axes = np.vstack((np.eye(2), np.column_stack((-edges[:, 1], edges[:, 0]))))
    hit = np.ones(len(boxes), dtype=bool)
    for axis in axes:
        projection = polygon @ axis
        middle, radius = center @ axis, extent @ np.abs(axis)
        hit &= (middle + radius >= projection.min()) & (middle - radius <= projection.max())
        if not np.any(hit):
            break
    return hit


def _angle_delta(after, before):
    return float((after - before + np.pi) % (2 * np.pi) - np.pi)


class _SE2Navigation:
    """Bounded 16-heading holonomic lattice with conservative swept-foot checks."""
    mode = "se2_rectangle"
    heading_count = 16

    def __init__(self, robot, objects, targets, options):
        self.options = options
        self.start = robot.position[:2].copy()
        self.initial_yaw = float(np.arctan2(robot.initial_pose[1, 0], robot.initial_pose[0, 0]))
        self.yaw_step = 2 * np.pi / self.heading_count
        measured = robot.base_world_vertices
        if measured is None:
            measured = _corners(robot.base_box)
        local = transform_points(measured, np.linalg.inv(robot.initial_pose))[:, :2]
        self.local_bounds = np.stack((local.min(axis=0), local.max(axis=0)))
        # The lattice is planar. Union the same measured corners' yaw-only
        # projection so measured roll/pitch cannot shrink their world footprint.
        yaw_rotation = self._rotation(self.initial_yaw)
        projected = (measured[:, :2] - self.start) @ yaw_rotation
        self.local_bounds[0] = np.minimum(self.local_bounds[0], projected.min(axis=0))
        self.local_bounds[1] = np.maximum(self.local_bounds[1], projected.max(axis=0))
        low, high = self.local_bounds
        self.local_polygon = np.array([[low[0], low[1]], [high[0], low[1]], [high[0], high[1]], [low[0], high[1]]])
        self.radius = float(np.linalg.norm(self.local_polygon, axis=1).max())
        points = np.asarray([self.start, *[_box(row["aabb"]).mean(axis=0)[:2] for row in targets]])
        minimum, maximum = points.min(axis=0) - 2., points.max(axis=0) + 2.
        self.state_cap = min(options.max_grid_cells, 250000)
        self.resolution = max(options.grid_resolution_m,
            np.sqrt(self.heading_count * np.prod(maximum - minimum) / self.state_cap))
        while True:
            self.lower = self.start - np.ceil((self.start - minimum) / self.resolution) * self.resolution
            shape_xy = np.ceil((maximum - self.lower) / self.resolution).astype(int) + 1
            self.shape = (self.heading_count, int(shape_xy[1]), int(shape_xy[0]))
            if np.prod(self.shape) <= self.state_cap:
                break
            self.resolution *= 1.01
        self.obstacles = []
        for row in objects:
            box = _box(row["aabb"])
            if box[0, 2] <= robot.base_box[1, 2] and box[1, 2] >= robot.base_box[0, 2]:
                self.obstacles.append((box[0, :2], box[1, :2], row["name"]))
        reach_low = self.lower - self.radius - options.collision_margin_m
        reach_high = self.lower + (shape_xy - 1) * self.resolution + self.radius + options.collision_margin_m
        self.boxes = np.asarray([[low, high] for low, high, _ in self.obstacles
            if np.all(high >= reach_low) and np.all(low <= reach_high)], float).reshape(-1, 2, 2)
        self.polygons = [self.local_polygon @ self._rotation(self.heading(k)).T for k in range(self.heading_count)]
        self.translation_shapes = {}
        for k, direction in product(range(self.heading_count), ((-1, 0), (1, 0), (0, -1), (0, 1))):
            delta = np.array(direction[::-1]) * self.resolution
            self.translation_shapes[k, direction] = _convex_hull_2d(np.vstack((self.polygons[k], self.polygons[k] + delta)))
        self.rotation_shapes = {}
        self.max_rotation_sample_step_rad = 0.
        for k, sign in product(range(self.heading_count), (-1, 1)):
            self.rotation_shapes[k, sign] = self._rotation_samples(self.heading(k), self.heading(k) + sign * self.yaw_step)
        self.stance_positions, self.stance_yaws = {}, {}
        self.previous, self.pose_cache = {}, {}
        self.failure = None
        self.initial = self.node(self.start, self.initial_yaw)
        if self.pose_blocked(self.start, self.initial_yaw):
            self.failure = "initial_base_rectangle_collision"
            return
        if self.pose_blocked(self.grid_position(self.initial), self.initial_yaw) or self.translation_blocked(
                self.start, self.grid_position(self.initial), self.initial_yaw):
            self.failure = "actual_start_to_lattice_sweep_blocked"
            return
        self.previous[self.initial] = None
        queue = deque([self.initial])
        while queue:
            node = queue.popleft()
            k, y, x = node
            origin = self.grid_position(node)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                other = (k, y + dy, x + dx)
                if (not 0 <= other[1] < self.shape[1] or not 0 <= other[2] < self.shape[2]
                        or other in self.previous or self._node_blocked(other)):
                    continue
                if not self._blocked(self.translation_shapes[k, (dy, dx)] + origin):
                    self.previous[other] = node
                    queue.append(other)
            for sign in (-1, 1):
                other = ((k + sign) % self.heading_count, y, x)
                if other in self.previous or self._node_blocked(other):
                    continue
                if not self._sampled_rotation_blocked(origin, self.rotation_shapes[k, sign]):
                    self.previous[other] = node
                    queue.append(other)

    @staticmethod
    def _rotation(yaw):
        return np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])

    def heading(self, k):
        return self.initial_yaw + k * self.yaw_step

    def node(self, point, yaw=None):
        x, y = np.rint((np.asarray(point) - self.lower) / self.resolution).astype(int)
        k = 0 if yaw is None else int(np.rint(_angle_delta(yaw, self.initial_yaw) / self.yaw_step)) % self.heading_count
        return k, int(y), int(x)

    def grid_position(self, node):
        return self.lower + np.array([node[2], node[1]]) * self.resolution

    def position(self, node):
        return self.stance_positions.get(node, self.grid_position(node))

    def _blocked(self, polygon, extra_inflation=0.):
        inflation = self.options.collision_margin_m + extra_inflation
        if not len(self.boxes):
            return False
        near = np.all(self.boxes[:, 1] + inflation >= polygon.min(axis=0), axis=1) & np.all(
            self.boxes[:, 0] - inflation <= polygon.max(axis=0), axis=1)
        return bool(np.any(polygon_aabb_intersections(polygon, self.boxes[near], inflation)))

    def pose_blocked(self, xy, yaw):
        return self._blocked(self.local_polygon @ self._rotation(yaw).T + xy)

    def _node_blocked(self, node):
        if node not in self.pose_cache:
            self.pose_cache[node] = self._blocked(self.polygons[node[0]] + self.grid_position(node))
        return self.pose_cache[node]

    def translation_blocked(self, begin, end, yaw):
        polygon = self.local_polygon @ self._rotation(yaw).T
        return self._blocked(_convex_hull_2d(np.vstack((polygon + begin, polygon + end))))

    def _rotation_samples(self, begin, end):
        delta = _angle_delta(end, begin)
        count = max(1, int(np.ceil(abs(delta) / np.deg2rad(5.))))
        step = abs(delta) / count
        self.max_rotation_sample_step_rad = max(self.max_rotation_sample_step_rad, step)
        inflation = 2 * self.radius * np.sin(step / 4)
        return ([self.local_polygon @ self._rotation(begin + fraction * delta).T
                 for fraction in np.linspace(0., 1., count + 1)], float(inflation))

    def _sampled_rotation_blocked(self, xy, samples):
        polygons, inflation = samples
        return any(self._blocked(polygon + xy, inflation) for polygon in polygons)

    def rotation_blocked(self, xy, begin, end):
        return self._sampled_rotation_blocked(xy, self._rotation_samples(begin, end))

    def route(self, node):
        current, result = node, []
        while current is not None:
            result.append([*self.grid_position(current).tolist(), self.heading(current[0])])
            current = self.previous[current]
        result = [[*self.start.tolist(), self.initial_yaw], *result[::-1]]
        if node in self.stance_positions:
            result.extend([[*self.stance_positions[node].tolist(), self.heading(node[0])],
                           [*self.stance_positions[node].tolist(), self.stance_yaws[node]]])
        for index in range(1, len(result)):
            result[index][2] = result[index - 1][2] + _angle_delta(result[index][2], result[index - 1][2])
        return result

    @staticmethod
    def _same_stance(point, yaw, other_point, other_yaw):
        return bool(np.allclose(point, other_point, rtol=0., atol=1e-9) and abs(_angle_delta(yaw, other_yaw)) <= 1e-9)

    def _stance_connection(self, point, yaw, reserved):
        _, y, x = self.node(point)
        nodes = []
        for node in product(range(self.heading_count), range(y - 1, y + 2), range(x - 1, x + 2)):
            if node not in self.previous:
                continue
            if node in self.stance_positions and not self._same_stance(
                    point, yaw, self.stance_positions[node], self.stance_yaws[node]):
                continue
            if node in reserved and not self._same_stance(point, yaw, *reserved[node]):
                continue
            nodes.append(node)
        nodes.sort(key=lambda node: np.linalg.norm(self.grid_position(node) - point) +
                   .1 * abs(_angle_delta(self.heading(node[0]), yaw)))
        for node in nodes:
            heading = self.heading(node[0])
            if not self.translation_blocked(self.grid_position(node), point, heading) and not self.rotation_blocked(point, heading, yaw):
                if node in self.stance_positions:
                    return node, self.stance_positions[node], self.stance_yaws[node]
                return node, point, yaw
        return None
