"""Measure furniture sites in installed BEHAVIOR layouts on CPU.

Call ``furniture_sites(asset_root, scene_name, json.loads(scene_path.read_text()))``
with the installed OmniGibson data path and its Python environment. Expose the
standalone ``pxr`` modules (Isaac Sim's omni.usd.libs extension also works) and
set OMNIGIBSON_NO_OMNIVERSE=1 for a process that runs without Kit.
"""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math
from pathlib import Path
import re

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from common.geometry import height_on_triangles

from .behavior_assets import MAP_RESOLUTION_M


_GRID_M = .02
_PLANE_TOLERANCE_M = .012
_CONTACT_MARGIN_M = .008
_UP_NORMAL = math.cos(math.radians(6))
_META_CONTAINERS = {'fillable', 'openfillable'}
_ARCHITECTURAL_DOORS = {'door', 'sliding_door', 'elevator_door', 'garage_door', 'gate'}
_SURFACE_EXCLUSIONS = {'periodic_table', 'ceiling_rack', 'coat_rack', 'coatrack', 'umbrella_rack'}
_SURFACE_WORDS = {
    'bar', 'bed', 'bench', 'bookcase', 'booth', 'cabinet', 'cart', 'chest', 'counter', 'countertop',
    'desk', 'dresser', 'dryer', 'freezer', 'fridge', 'grill', 'locker', 'microwave', 'nightstand',
    'ottoman', 'oven', 'pedestal', 'rack', 'shelf', 'sideboard', 'sink', 'stand', 'stove', 'table',
    'taboret', 'wardrobe', 'washer', 'worktop',
}
# Architectural meshes and elevated scenery are represented by the layout maps.
_SCENERY = {
    'background', 'baseboard', 'bush', 'ceilings', 'floors', 'garden_plant', 'grass', 'lawn',
    'low_resolution_tree', 'pillar', 'roof', 'structural_element', 'tree', 'vine', 'walls',
    'chandelier', 'fire_sprinkler', 'picture', 'painting', 'portrait', 'security_camera',
    'fixed_window', 'wall_nail', 'wall_socket', 'wall_clock', 'wall_mounted_loudspeaker', 'room_ventilator',
}
_HANDLE_NAME = re.compile(r'handle|knob|pull|lever', re.IGNORECASE)
_CORNERS = np.array(list(product((-1., 1.), repeat=3)))
_CUBE_TRIANGLES = np.array([
    [0, 2, 4], [2, 6, 4], [1, 5, 3], [3, 5, 7], [0, 4, 1], [4, 5, 1],
    [2, 3, 6], [3, 7, 6], [0, 1, 2], [1, 3, 2], [4, 6, 5], [5, 6, 7],
])


@dataclass
class _Mesh:
    path: str
    link: str
    triangles: np.ndarray
    points: np.ndarray
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def make(cls, path, link, points, triangles):
        return cls(path, link, triangles, points, points.min(axis=0), points.max(axis=0))

    def transform(self, linear, offset):
        return self.make(self.path, self.link, self.points @ linear + offset,
                         self.triangles @ linear + offset)


@dataclass
class _Joint:
    name: str
    parent: str
    child: str
    kind: str
    pivot: np.ndarray
    axis: np.ndarray
    limits: tuple
    open_direction: int | None


@dataclass
class _Model:
    root: str
    native_bbox: np.ndarray
    collision: list
    visual: list
    guides: list
    joints: list
    links: tuple


class _Rooms:
    def __init__(self, root, scene):
        import cv2

        layout = root / 'scenes' / scene / 'layout'
        self.labels = cv2.imread(str(layout / 'floor_insseg_0.png'), cv2.IMREAD_GRAYSCALE)
        semantic = cv2.imread(str(layout / 'floor_semseg_0.png'), cv2.IMREAD_GRAYSCALE)
        if self.labels is None or semantic is None:
            raise FileNotFoundError(f'Native room maps are missing for {scene}.')
        categories = (root / 'metadata' / 'room_categories.txt').read_text().splitlines()
        label_ids, first_pixels = np.unique(self.labels, return_index=True)
        counts = defaultdict(int)
        self.names = {}
        for label, first in zip(label_ids, first_pixels):
            if not label:
                continue
            category = categories[semantic.flat[first] - 1]
            self.names[label] = f'{category}_{counts[category]}'
            counts[category] += 1
        self.name_set = set(self.names.values())
        self.centre = np.asarray(self.labels.shape) / 2

    def at(self, point):
        row, col = (np.asarray(point[:2])[::-1] / MAP_RESOLUTION_M + self.centre).astype(int)
        if 0 <= row < self.labels.shape[0] and 0 <= col < self.labels.shape[1]:
            return self.names.get(self.labels[row, col])
        return None

    def resolve(self, point, declared, facing=None):
        # A doorway can face rooms on both sides of its native object position.
        if facing is not None:
            for distance in (.10, .23, .38):
                room = self.at(np.asarray(point) + facing * distance)
                if room:
                    return room, 'native_room_map_on_interaction_side'
        mapped = self.at(point)
        if mapped and (not declared or mapped in declared):
            return mapped, 'native_room_map_at_site'
        if declared:
            return declared[0], 'native_instance_room_assignment'
        if mapped:
            return mapped, 'native_room_map_at_site'
        return None, None


@contextmanager
def _open_stage(path):
    from pxr import Usd

    if path.is_file():
        yield Usd.Stage.Open(str(path))
        return
    from omnigibson.utils.asset_utils import decrypted, extracted

    # This is the same no-simulation inspection API used by OmniGibson's
    # get_attachment_meta_links and get_all_object_category_models_with_abilities.
    with decrypted(str(path) + '.encrypted') as archive, extracted(archive, usd_only=True) as usd:
        yield Usd.Stage.Open(usd)


def _triangle_indices(counts, indices):
    if np.all(counts == 3):
        return indices.reshape(-1, 3)
    result = []
    offsets = np.r_[0, counts.cumsum()]
    for size in np.unique(counts[counts >= 3]):
        polygon = indices[offsets[:-1][counts == size, None] + np.arange(size)]
        result.extend(polygon[:, [0, j, j + 1]] for j in range(1, size - 1))
    return np.concatenate(result) if result else np.empty((0, 3), dtype=int)


def _read_mesh(prim, link, cache, to_root, meters):
    from pxr import UsdGeom

    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get())
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        faces = _triangle_indices(counts, indices)
        if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
            faces = faces[:, ::-1]
    else:
        points = _CORNERS * (UsdGeom.Cube(prim).GetSizeAttr().Get() * .5)
        faces = _CUBE_TRIANGLES
    if not len(points) or not len(faces):
        return None
    transform = np.asarray(cache.GetLocalToWorldTransform(prim)) @ to_root
    if np.linalg.det(transform[:3, :3]) < 0:
        faces = faces[:, ::-1]
    points = ((points @ transform[:3, :3] + transform[3, :3]) * meters).astype(np.float32)
    return _Mesh.make(str(prim.GetPath()), link, points, points[faces])


def _joint_data(prim, link_frames, meters, opened, tagged, infer_opening):
    from pxr import UsdPhysics

    native = UsdPhysics.Joint(prim)
    parents = native.GetBody0Rel().GetTargets()
    children = native.GetBody1Rel().GetTargets()
    if not parents or not children:
        return None
    parent, child = parents[0].name, children[0].name
    if parent not in link_frames or child not in link_frames or not native.GetJointEnabledAttr().Get():
        return None
    name = prim.GetName()
    pivot = np.asarray(native.GetLocalPos0Attr().Get()) @ link_frames[parent][:3, :3] + link_frames[parent][3, :3]
    if prim.IsA(UsdPhysics.FixedJoint):
        return _Joint(name, parent, child, 'fixed', pivot * meters, np.zeros(3), (0., 0.), None)
    if prim.IsA(UsdPhysics.PrismaticJoint):
        native = UsdPhysics.PrismaticJoint(prim)
        kind, units = 'prismatic', meters
    elif prim.IsA(UsdPhysics.RevoluteJoint):
        native = UsdPhysics.RevoluteJoint(prim)
        kind, units = 'revolute', math.pi / 180
    else:
        return None
    quat = native.GetLocalRot0Attr().Get()
    joint_rotation = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix().T
    axis = np.eye(3)['XYZ'.index(native.GetAxisAttr().Get())] @ joint_rotation @ link_frames[parent][:3, :3]
    axis /= np.linalg.norm(axis)
    lower, upper = (float(attr.Get()) * units for attr in (native.GetLowerLimitAttr(), native.GetUpperLimitAttr()))
    direction = opened.get(name)
    if direction is None and (child in tagged or (not opened and infer_opening)):
        direction = 1 if abs(upper) >= abs(lower) else -1
    return _Joint(name, parent, child, kind, pivot * meters, axis, (lower, upper), direction)


@lru_cache(maxsize=768)
def _read_model(asset_root, category, model, infer_opening):
    from pxr import UsdGeom, UsdPhysics

    path = asset_root / 'objects' / category / model / 'usd' / f'{model}.usdz'
    if not path.is_file() and not Path(str(path) + '.encrypted').is_file():
        return None
    with _open_stage(path) as stage:
        root = stage.GetDefaultPrim()
        links = {p.GetName(): p for p in root.GetChildren() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        base = links.get('base_link') or next(iter(links.values()), None)
        if base is None:
            return None
        cache = UsdGeom.XformCache()
        to_root = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(base)))
        meters = UsdGeom.GetStageMetersPerUnit(stage)
        frames = {name: np.asarray(cache.GetLocalToWorldTransform(prim)) @ to_root
                  for name, prim in links.items()}
        metadata = root.GetCustomDataByKey('metadata') or {}
        raw_opened = metadata.get('openable_joint_ids') or {}
        opened = {}
        if isinstance(raw_opened, dict):
            for value in raw_opened.values():
                if isinstance(value, str):
                    opened[value] = 1
                elif len(value):
                    opened[str(value[0])] = int(value[1]) if len(value) > 1 else 1
        tagged = {name for name, tags in (metadata.get('link_tags') or {}).items() if 'openable' in tags}
        meta_links = {name: prim.GetAttribute('ig:metaLinkType').Get() for name, prim in links.items()
                      if prim.GetAttribute('ig:isMetaLink') and prim.GetAttribute('ig:isMetaLink').Get()}
        collision, visual, guides, joints = [], [], [], []
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.Joint):
                row = _joint_data(prim, frames, meters, opened, tagged, infer_opening)
                if row:
                    joints.append(row)
                continue
            if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube)):
                continue
            relative = prim.GetPath().MakeRelativePath(root.GetPath()).pathString
            link = relative.split('/')[0]
            if link not in links:
                continue
            kind = meta_links.get(link)
            collision_api = UsdPhysics.CollisionAPI(prim)
            if kind in _META_CONTAINERS:
                target = guides
            elif not kind and collision_api and collision_api.GetCollisionEnabledAttr().Get():
                target = collision
            elif not kind and (infer_opening or _HANDLE_NAME.search(link) or _HANDLE_NAME.search(prim.GetName())):
                target = visual
            else:
                continue
            mesh = _read_mesh(prim, link, cache, to_root, meters)
            if mesh is not None:
                target.append((mesh, kind) if target is guides else mesh)
        return _Model(base.GetName(), np.asarray(root.GetAttribute('ig:nativeBB').Get()) * meters,
                      collision, visual, guides, joints, tuple(frames))


def _transforms(model, scale, orientation, position, joint_positions):
    """Apply saved joint positions to authored link geometry in scene-world metres."""
    rest_linear = np.diag(scale) @ orientation
    transforms = {model.root: (rest_linear, position)}
    joint_rows = {}
    moving = [joint for joint in model.joints if joint.kind != 'fixed']
    saved = len(moving) == len(joint_positions)
    values = dict(zip((joint.name for joint in moving), joint_positions)) if saved else {}
    children = defaultdict(list)
    for joint in model.joints:
        children[joint.parent].append(joint)
    pending = [model.root]
    while pending:
        parent = pending.pop()
        parent_linear, parent_offset = transforms[parent]
        for joint in children[parent]:
            if joint.child in transforms:
                continue
            pivot = joint.pivot @ parent_linear + parent_offset
            axis = joint.axis @ parent_linear
            if joint.kind != 'fixed':
                # USD stores single-axis joint limits; OmniGibson stores angles in
                # radians and translational position in already-scaled metres.
                axis /= np.linalg.norm(axis)
                value = float(values.get(joint.name, 0.))
                limit_scale = scale[np.argmax(np.abs(joint.axis))] if joint.kind == 'prismatic' else 1.
                limits = [float(limit_scale * bound) if np.isfinite(bound) else None for bound in joint.limits]
                joint_rows[joint.name] = {'name': joint.name, 'kind': joint.kind, 'link': joint.child,
                                          'parent_link': joint.parent, 'axis_world': axis.tolist(),
                                          'pivot_world_m': pivot.tolist(), 'limits': limits,
                                          'value': value if saved else None,
                                          'unit': 'm' if joint.kind == 'prismatic' else 'rad',
                                          'open_direction': joint.open_direction}
                if joint.kind == 'prismatic':
                    transforms[joint.child] = parent_linear, parent_offset + axis * value
                else:
                    rotation = Rotation.from_rotvec(axis * value).as_matrix().T
                    transforms[joint.child] = parent_linear @ rotation, (parent_offset - pivot) @ rotation + pivot
            else:
                transforms[joint.child] = parent_linear, parent_offset
            pending.append(joint.child)
    for link in model.links:
        transforms.setdefault(link, (rest_linear, position))
    return transforms, joint_rows, saved


def _is_surface(category):
    return category not in _SURFACE_EXCLUSIONS and (
        bool(set(category.split('_')) & _SURFACE_WORDS) or category in {'display_case', 'flat_top_grill'})


def _furniture_instances(asset_root, scene_data):
    registry = scene_data['state']['registry']['object_registry']
    for name, record in sorted(scene_data['objects_info']['init_info'].items()):
        args = record['args']
        category, model_id = args.get('category'), args.get('model')
        state = registry.get(name, {})
        root = state.get('root_link')
        if not category or not model_id or not root or args.get('visual_only'):
            continue
        if category in _SCENERY or category.endswith('light'):
            continue
        surfacing = _is_surface(category)
        infer_opening = bool(state.get('joint_pos')) and (surfacing or category in _ARCHITECTURAL_DOORS
            or category in {'openable_window', 'shower_stall', 'trash_can', 'public_trash_can', 'toy_box', 'hamper'})
        model = _read_model(asset_root, category, model_id, infer_opening)
        if model is None or not model.collision:
            continue
        orientation = Rotation.from_quat(root['ori']).as_matrix().T
        scale_arg = args.get('scale')
        if scale_arg is None and args.get('bounding_box') is not None:
            scale_arg = np.divide(args['bounding_box'], model.native_bbox, out=np.ones(3),
                                  where=model.native_bbox > 1e-4)
        scale = np.broadcast_to(1. if scale_arg is None else scale_arg, (3,))
        origin = np.asarray(root['pos'])
        transforms, joints, saved = _transforms(model, scale, orientation, origin, state.get('joint_pos', ()))
        yaw = math.atan2(orientation[0, 1], orientation[0, 0])
        heading = Rotation.from_rotvec([0., 0., yaw]).as_matrix().T
        collision = [mesh.transform(*transforms[mesh.link]) for mesh in model.collision]
        low = np.min([mesh.low for mesh in collision], axis=0)
        high = np.max([mesh.high for mesh in collision], axis=0)
        # The measurement frame is horizontal, translated to the native root pose.
        local_collision = [mesh.transform(heading.T, -origin @ heading.T) for mesh in collision]
        local_low = np.min([mesh.low for mesh in local_collision], axis=0)
        local_high = np.max([mesh.high for mesh in local_collision], axis=0)
        local_centre = (local_low + local_high) / 2
        in_rooms = args.get('in_rooms') or ()
        yield {
            'name': name, 'category': category, 'model_id': model_id, 'model': model,
            'declared': [in_rooms] if isinstance(in_rooms, str) else list(in_rooms),
            'origin': origin, 'heading': heading, 'yaw': yaw,
            'scale': scale, 'surfacing': surfacing, 'transforms': transforms, 'joints': joints,
            'saved_joints': saved, 'collision': collision, 'local_collision': local_collision,
            'bounds': np.array([low, high]),
            'footprint': {'position': (local_centre @ heading + origin)[:2].tolist(),
                          'half_extents_m': ((local_high - local_low) / 2)[:2].tolist(), 'yaw_rad': yaw},
        }


def _vector_row(values):
    return np.round(values, 6).tolist()


def _site(room_maps, instance, kind, key, point, half, evidence, *, facing=None, yaw=None, **other):
    declared = [name for name in instance['declared'] if name in room_maps.name_set]
    room, room_source = room_maps.resolve(point, declared, facing)
    if room is None:
        return None
    return {
        'room': room, 'id': f'{instance["name"]}:{kind}:{key}', 'kind': kind, 'parent': instance['name'],
        'category': instance['category'], 'model': instance['model_id'], 'position': _vector_row(point),
        'half_extents_m': _vector_row(half), 'yaw_rad': instance['yaw'] if yaw is None else yaw,
        'frame': 'world', 'parent_bounds_xy_m': _vector_row(instance['bounds'][:, :2]),
        'parent_footprint': instance['footprint'],
        'evidence': {**evidence, 'room_source': room_source, 'declared_rooms': declared,
                     'instance_scale': _vector_row(instance['scale'])},
        **other,
    }


def _planes(collision):
    for mesh in collision:
        triangles = mesh.triangles
        cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        areas = np.linalg.norm(cross, axis=1)
        up = (cross[:, 2] > _UP_NORMAL * areas) & (areas > 1e-8)
        if up.any():
            yield mesh, triangles[up]


def _plane_groups(collision):
    by_link = defaultdict(list)
    for mesh, triangles in _planes(collision):
        by_link[mesh.link].append((mesh, triangles))
    for link, parts in by_link.items():
        triangles = np.concatenate([points for _, points in parts])
        owners = np.repeat(np.arange(len(parts)), [len(points) for _, points in parts])
        heights = triangles[:, :, 2].mean(axis=1)
        order = heights.argsort()
        first = 0
        while first < len(triangles):
            end = heights[order].searchsorted(heights[order[first]] + _PLANE_TOLERANCE_M, side='right')
            selected = order[first:end]
            group = triangles[selected]
            if np.ptp(group.reshape(-1, 3)[:, :2], axis=0).min() >= 2 * _GRID_M:
                yield link, group, [parts[i][0].path for i in np.unique(owners[selected])]
            first = end


def _paint(mask, polygon, origin, value):
    import cv2

    pixels = np.rint((polygon - origin) * (256 / _GRID_M)).astype('int32')
    cv2.fillConvexPoly(mask, pixels, value, shift=8)


def _clip_footprint(mesh, bottom, top):
    """Project a convex collision piece clipped to the clearance height."""
    import cv2

    if mesh.high[2] <= bottom or mesh.low[2] >= top:
        return None
    points = [mesh.points[(mesh.points[:, 2] >= bottom) & (mesh.points[:, 2] <= top)]]
    a = mesh.triangles.reshape(-1, 3)
    b = mesh.triangles[:, [1, 2, 0]].reshape(-1, 3)
    z0, z1 = a[:, 2], b[:, 2]
    for bound in (bottom, top):
        crossing = (z0 < bound) != (z1 < bound)
        aa, bb = a[crossing], b[crossing]
        fraction = (bound - aa[:, 2]) / (bb[:, 2] - aa[:, 2])
        points.append(aa + (bb - aa) * fraction[:, None])
    xy = np.concatenate(points)[:, :2]
    if len(xy) < 3:
        return None
    return cv2.convexHull(np.ascontiguousarray(xy, dtype=np.float32)).reshape(-1, 2)


def _rectangle(mask):
    """Largest fully covered rectangle resolved by at least two cells per axis."""
    heights = np.zeros(mask.shape[1], dtype=np.int32)
    best_area = 0
    best = None
    for y, row in enumerate(mask):
        heights = (heights + 1) * row
        stack = []
        for x, height in enumerate([*heights.tolist(), 0]):
            start = x
            while stack and stack[-1][1] > height:
                start, previous = stack.pop()
                width = x - start
                area = width * previous
                if width >= 2 and previous >= 2 and area > best_area:
                    best_area, best = area, (start, y + 1 - previous, x, y + 1)
            if height and (not stack or stack[-1][1] < height):
                stack.append((start, height))
    return best


def _nearby_obstacles(instance, neighbours):
    heading, origin = instance['heading'], instance['origin']
    return [mesh.transform(heading.T, -origin @ heading.T)
            for neighbour in neighbours for mesh in neighbour['collision']]


def _headroom(meshes, lower, upper, above):
    """Measure the first overlap with the upright prism over one patch."""
    import cv2

    rectangle = np.array([lower, [upper[0], lower[1]], upper, [lower[0], upper[1]]], np.float32)
    ceiling = math.inf
    for mesh in meshes:
        if (mesh.high[2] <= above or mesh.low[2] >= ceiling
                or np.any(mesh.high[:2] <= lower) or np.any(mesh.low[:2] >= upper)):
            continue
        end = min(ceiling, mesh.high[2] + 1e-6)
        polygon = _clip_footprint(mesh, above, end)
        if polygon is None or len(polygon) < 3 or cv2.intersectConvexConvex(polygon, rectangle)[0] <= 0:
            continue
        start = max(above, mesh.low[2])
        while end - start > _GRID_M / 2:
            middle = (start + end) / 2
            polygon = _clip_footprint(mesh, above, middle)
            if polygon is not None and len(polygon) >= 3 and cv2.intersectConvexConvex(polygon, rectangle)[0] > 0:
                end = middle
            else:
                start = middle
        ceiling = min(ceiling, start)
    return ceiling


def _surface_sites(rooms, instance, nearby, enclosed):
    import cv2

    if not instance['surfacing']:
        return
    collision = instance['local_collision']
    blockers = collision + nearby
    heading, origin = instance['heading'], instance['origin']
    moving = {joint.child for joint in instance['model'].joints if joint.open_direction is not None}
    for level, (link, triangles, mesh_paths) in enumerate(_plane_groups(collision)):
        if link in moving:
            # Drawer floors have their own storage records and opening state.
            continue
        flat = triangles.reshape(-1, 3)
        low, high = flat.min(axis=0), flat.max(axis=0)
        grid_origin = low[:2] - 2 * _GRID_M
        xsize, ysize = np.ceil((high[:2] - grid_origin) / _GRID_M).astype(int) + 3
        mask = np.zeros((ysize, xsize), np.uint8)
        for triangle in triangles:
            _paint(mask, triangle[:, :2], grid_origin, 1)
        # One grid cell of erosion keeps rectangle corners away from aliases
        # along bevels, seams, circular rims and cut-outs.
        mask = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8))
        bottom = float(high[2] + _CONTACT_MARGIN_M)
        top = bottom + _CONTACT_MARGIN_M
        occupied = set()
        for mesh in blockers:
            if np.any(mesh.high[:2] < low[:2]) or np.any(mesh.low[:2] > high[:2]):
                continue
            edges = _clip_footprint(mesh, bottom, top)
            if edges is not None:
                _paint(mask, edges, grid_origin, 0)
                occupied.add(mesh.path)
        for guide, floor_z in enclosed:
            if abs(floor_z - high[2]) <= .045:
                corners = np.array([guide.low[:2], [guide.high[0], guide.low[1]],
                                    guide.high[:2], [guide.low[0], guide.high[1]]])
                _paint(mask, corners, grid_origin, 0)
        patch = 0
        while (rect := _rectangle(mask)) is not None:
            x0, y0, x1, y1 = rect
            mask[y0:y1, x0:x1] = 0
            xy = grid_origin + np.array([(x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2]) * _GRID_M
            hit, heights = height_on_triangles(triangles, xy)
            if not hit.any():
                continue
            index = np.flatnonzero(hit)[np.argmax(heights[hit])]
            point = np.r_[xy, heights[index]] @ heading + origin
            face = triangles[index]
            normal = np.cross(face[1] - face[0], face[2] - face[0])
            normal = (normal / np.linalg.norm(normal)) @ heading
            half = np.array([x1 - x0, y1 - y0, 0.]) * (_GRID_M / 2)
            ceiling = _headroom(blockers, xy - half[:2], xy + half[:2], top)
            evidence = {'source': 'native_collision_support_faces', 'collision_prims': mesh_paths,
                        'grid_resolution_m': _GRID_M, 'headroom_resolution_m': _GRID_M / 2,
                        'intersecting_collision_prim_count': len(occupied)}
            yield _site(rooms, instance, 'surface', f'{link}:{level}:{patch}', point, half, evidence,
                        link=link, support_z_m=float(point[2]), support_normal_world=_vector_row(normal),
                        headroom_m=round(ceiling - high[2], 6) if np.isfinite(ceiling) else None)
            patch += 1


def _inscribed_guide_box(mesh):
    """Fit a yaw-aligned box within the same convex vertex volume used by OG."""
    try:
        equations = ConvexHull(mesh.points).equations
    except QhullError:
        return None
    normals, offsets = equations[:, :3], equations[:, 3]
    centre = mesh.points.mean(axis=0) * .35 + (mesh.low + mesh.high) * .325
    half = (mesh.high - mesh.low) / 2
    slack = -(normals @ centre + offsets) - .002
    ratios = slack / (np.abs(normals) @ half)
    half *= min(1., max(0., ratios.min()))
    if min(half) < .002:
        return None
    return centre, half


def _guide_parent(instance, guide_link):
    return next((joint.parent for joint in instance['model'].joints if joint.child == guide_link),
                instance['model'].root)


def _floor_under_guide(instance, support_link, centre, guide_bottom):
    hits = []
    for mesh, triangles in _planes(instance['local_collision']):
        if mesh.link != support_link and mesh.link != instance['model'].root:
            continue
        if mesh.low[2] > guide_bottom + .045 or mesh.high[2] < guide_bottom - .075:
            continue
        if np.any(centre[:2] < mesh.low[:2]) or np.any(centre[:2] > mesh.high[:2]):
            continue
        hit, heights = height_on_triangles(triangles, centre[:2])
        hits.extend((float(z), mesh.path, mesh.link) for z in heights[hit]
                    if guide_bottom - .075 <= z <= guide_bottom + .045)
    if hits:
        return min(hits, key=lambda row: abs(row[0] - guide_bottom))
    return float(guide_bottom), None, support_link


def _opening(instance, support_link, guide, centre, half, kind):
    heading, origin = instance['heading'], instance['origin']
    joints = [row for row in instance['joints'].values() if row['open_direction'] is not None]
    direct = [row for row in joints if row['link'] == support_link]
    front = []
    lids = []
    if not direct and kind == 'fillable':
        # Match a door to each compartment by the flap's projected opening
        # overlap. Native front is positive X for the furnished storage assets.
        for joint in joints:
            if joint['kind'] != 'revolute':
                continue
            meshes = [mesh for mesh in instance['local_collision'] if mesh.link == joint['link']]
            if not meshes:
                continue
            low = np.min([mesh.low for mesh in meshes], axis=0)
            high = np.max([mesh.high for mesh in meshes], axis=0)
            overlap = np.minimum(high, guide.high) - np.maximum(low, guide.low)
            spans = high - low
            if low[2] > centre[2] and spans[2] < min(spans[:2]) * .5 and np.all(overlap[:2] > .02):
                lids.append(joint)
            elif high[0] > centre[0] and np.all(overlap[1:] > .02):
                front.append(joint)
        direct = front or lids
    if front:
        opening_centre = np.array([guide.high[0], centre[1], centre[2]])
        opening_half = np.array([0., half[1], half[2]])
        normal = heading[0]
    else:
        opening_centre = np.r_[centre[:2], guide.high[2]]
        opening_half = np.r_[half[:2], 0.]
        normal = np.array([0., 0., 1.])
    return {'mode': 'front' if front else 'top', 'position': _vector_row(opening_centre @ heading + origin),
            'half_extents_m': _vector_row(opening_half), 'normal_world': _vector_row(normal),
            'joint_names': [joint['name'] for joint in direct],
            'joints': direct, 'requires_opening': bool(direct),
            'source': 'native_container_metatype_and_associated_joint_geometry'}


def _interior_sites(rooms, instance, enclosed):
    heading, origin = instance['heading'], instance['origin']
    for authored, kind in instance['model'].guides:
        transform, translation = instance['transforms'][authored.link]
        guide = authored.transform(transform @ heading.T, (translation - origin) @ heading.T)
        inscribed = _inscribed_guide_box(guide)
        if inscribed is None:
            continue
        centre, half = inscribed
        link = _guide_parent(instance, guide.link)
        bottom, support_prim, support_link = _floor_under_guide(instance, link, centre, guide.low[2])
        # Native guide volume can extend a few millimetres below the contact
        # mesh. Keep the supplied box above the measured physical bottom.
        bound_low = max(centre[2] - half[2], bottom)
        bound_high = centre[2] + half[2]
        if bound_high - bound_low < .004:
            continue
        centre[2] = (bound_low + bound_high) / 2
        half[2] = (bound_high - bound_low) / 2
        point = centre @ heading + origin
        opening = _opening(instance, link, guide, centre, half, kind)
        if kind == 'fillable' and opening['requires_opening']:
            enclosed.append((guide, bottom))
        evidence = {'source': 'native_container_guide_and_collision_support', 'guide_prim': guide.path,
                    'guide_type': kind, 'guide_link': guide.link, 'support_prim': support_prim,
                    'bottom_source': 'native_collision_geometry' if support_prim else 'native_guide_minimum'}
        yield _site(rooms, instance, 'interior', guide.path.lstrip('/').replace('/', ':'), point, half, evidence,
                    link=link, support_link=support_link, bottom_z_m=float(bottom + origin[2]),
                    support_z_m=float(bottom + origin[2]), opening=opening)


def _contact_on_mesh(mesh, normal):
    # Intersect the feature's centre ray with an authored triangle. The
    # nearest feature vertex remains on the mesh if the centre crosses a gap.
    projected = mesh.points @ normal
    outward = np.argmax(projected)
    side = np.array([-normal[1], normal[0], 0.])
    coordinates = np.stack((side, [0., 0., 1.], normal), axis=1)
    transformed = mesh.triangles @ coordinates
    low = transformed.min(axis=(0, 1))
    high = transformed.max(axis=(0, 1))
    xy = (low[:2] + high[:2]) / 2
    hit, depth = height_on_triangles(transformed, xy)
    return np.r_[xy, depth[hit].max()] @ coordinates.T if hit.any() else mesh.points[outward]


def _handle_features(meshes, panel_link, normal, pivot):
    if not meshes:
        return []
    side = np.array([-normal[1], normal[0], 0.])
    frame = np.stack((normal, side, [0., 0., 1.]), axis=1)
    bounds = np.asarray([[points.min(axis=0), points.max(axis=0)]
                         for mesh in meshes for points in [mesh.points @ frame]])
    spans = bounds[:, 1] - bounds[:, 0]
    centre = bounds.mean(axis=1)
    panel = np.array([mesh.link == panel_link for mesh in meshes])
    area = spans[:, 1] * spans[:, 2]
    thin = spans[:, 0] < np.maximum(spans[:, 1], spans[:, 2]) * .45
    slabs = panel & thin & (area >= .008)
    broad = slabs & (area >= area[slabs].max() * .12) if slabs.any() else slabs
    choices = []
    for idx, mesh in enumerate(meshes):
        if _HANDLE_NAME.search(mesh.path):
            choices.append((1., mesh, 'named_native_link_or_mesh'))
            continue
        close = np.all((centre[idx, 1:] >= bounds[:, 0, 1:] - .04)
                       & (centre[idx, 1:] <= bounds[:, 1, 1:] + .04), axis=1)
        reference = broad & (area > area[idx] * 1.65)
        if (reference & close).any():
            # Keep a nearby panel for tangential context and an exterior slab
            # baseline so side trim cannot be compared to the drawer back.
            in_context = reference & close
        else:
            in_context = reference & (area > area[idx] * 3)
        if not in_context.any():
            continue
        projection = bounds[idx, 1, 0] - bounds[reference, 1, 0].max()
        major, minor = max(spans[idx, 1:]), min(spans[idx, 1:])
        if not (.006 <= projection <= .16 and .020 <= major <= .90 and .004 <= minor <= .18):
            continue
        # Thin colliders lying next to the revolute axis commonly represent
        # hinges. A handle can sit at a door edge farther from that axis.
        lever_arm = abs((centre[idx] - pivot @ frame)[1]) if pivot is not None else .5
        if lever_arm < .055:
            continue
        score = 3 * projection + .01 * min(major / .07, 3.) + .012 * min(lever_arm, 1.)
        choices.append((score, mesh, 'native_protrusion_from_panel_collision_mesh'))
    return sorted(choices, key=lambda row: (-row[0], row[1].path))


def _interaction_sites(rooms, instance):
    model = instance['model']
    children = defaultdict(list)
    for joint in model.joints:
        children[joint.parent].append(joint)
    for joint in model.joints:
        if joint.open_direction is None:
            continue
        moving = instance['joints'].get(joint.name)
        if moving is None:
            continue
        linked = {joint.child}
        pending = [joint.child]
        while pending:
            for child in children[pending.pop()]:
                if child.open_direction is None:
                    linked.add(child.child)
                    pending.append(child.child)
        meshes = [mesh for mesh in instance['collision'] if mesh.link in linked]
        named = [mesh for mesh in model.visual if mesh.link in linked and _HANDLE_NAME.search(mesh.path)]
        meshes.extend(mesh.transform(*instance['transforms'][mesh.link]) for mesh in named
                      if not any(collider.link == mesh.link and _HANDLE_NAME.search(collider.path)
                                 for collider in meshes))
        local_front = instance['transforms'][joint.child][0][0].copy()
        local_front[2] = 0.
        if np.linalg.norm(local_front) < .1:
            continue
        local_front /= np.linalg.norm(local_front)
        architecture = instance['category'] in _ARCHITECTURAL_DOORS or instance['category'] == 'openable_window'
        horizontal_axis = np.asarray(moving['axis_world']) * np.array([1., 1., 0.])
        if not architecture and joint.kind == 'prismatic' and np.linalg.norm(horizontal_axis) > .4:
            local_front = horizontal_axis * joint.open_direction / np.linalg.norm(horizontal_axis)
        sides = (1, -1) if architecture else (1,)
        used = set()
        for side in sides:
            normal = local_front * side
            pivot = np.asarray(moving['pivot_world_m']) if joint.kind == 'revolute' else None
            candidates = _handle_features(meshes, joint.child, normal, pivot)
            if not candidates:
                continue
            _, feature, method = candidates[0]
            if feature.path in used:
                continue
            used.add(feature.path)
            point = _contact_on_mesh(feature, normal)
            yaw = math.atan2(normal[1], normal[0])
            evidence = {'source': method, 'feature_prim': feature.path, 'opening_link': joint.child}
            yield _site(rooms, instance, 'interaction', f'{joint.name}:{side:+d}', point, np.zeros(3), evidence,
                        facing=normal if architecture else None, yaw=yaw, facing_normal_world=_vector_row(normal),
                        link=feature.link, joint=moving,
                        interaction='pull' if joint.kind == 'prismatic' and not architecture else 'handle')


def furniture_sites(asset_root: Path, scene_name: str, scene_data: dict) -> list[dict]:
    """Return world-metre surfaces, interiors and attached-part contact points.

    A surface has a horizontal yaw-frame footprint at the measured contact
    elevation. An interior position is the centre of its inscribed volume.
    An interaction position lies on its cited mesh. Its normal faces outwards.
    """
    root = Path(asset_root).resolve()
    rooms = _Rooms(root, scene_name)
    instances = list(_furniture_instances(root, scene_data))
    if not instances:
        return []
    bounds = np.array([instance['bounds'] for instance in instances])
    result = []
    for index, instance in enumerate(instances):
        neighbours = np.all(bounds[:, 0, :2] <= bounds[index, 1, :2], axis=1) & np.all(
            bounds[:, 1, :2] >= bounds[index, 0, :2], axis=1)
        neighbours &= bounds[:, 1, 2] >= bounds[index, 0, 2]
        neighbours[index] = False
        nearby = _nearby_obstacles(instance, [instances[i] for i in np.flatnonzero(neighbours)]) if instance['surfacing'] else []
        enclosed = []
        interiors = [site for site in _interior_sites(rooms, instance, enclosed) if site]
        result.extend(site for site in _surface_sites(rooms, instance, nearby, enclosed) if site)
        result.extend(interiors)
        result.extend(site for site in _interaction_sites(rooms, instance) if site)
    return result
