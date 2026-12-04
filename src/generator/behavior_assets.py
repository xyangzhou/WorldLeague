"""Read BEHAVIOR-1K assets for reference layouts.

Set OMNIGIBSON_DATA_PATH or pass the asset root to pickup_layout, then supply
a scene model, a list of (category, optional model) pairs, and support categories.
"""

from collections import Counter, defaultdict
from itertools import cycle, islice
import json
import os
from pathlib import Path

import numpy as np


# Native OmniGibson SegmentationMap and TraversableMap use centimetre images.
MAP_RESOLUTION_M = .01


def asset_root():
    """Return the BEHAVIOR-1K asset directory configured for OmniGibson."""
    return (Path(os.environ['OMNIGIBSON_DATA_PATH']).expanduser() / 'behavior-1k-assets').resolve()


def scene_names(root):
    """List installed scene models with a furnished scene record."""
    return sorted(path.name for path in (Path(root) / 'scenes').iterdir()
                  if (path / 'json' / f'{path.name}_best.json').is_file())


def asset_models(root, category):
    """List installed model identifiers for the named BEHAVIOR category."""
    path = Path(root) / 'objects' / category
    return sorted(model.name for model in path.glob('*') if model.is_dir() and not model.name.startswith('.'))


def _pickup_models(root, pickups, count):
    available = {category: asset_models(root, category) for category in dict(pickups)}
    reserved = defaultdict(set)
    for category, model in pickups:
        if not available[category] or (model is not None and model not in available[category]):
            raise ValueError(f'BEHAVIOR model {category}/{model} is unavailable.')
        if model is not None:
            reserved[category].add(model)
    chosen = []
    for category, model in islice(cycle(pickups), count):
        if model is None:
            model = next((item for item in available[category] if item not in reserved[category]),
                         available[category][0])
            reserved[category].add(model)
        chosen.append((category, model))
    return chosen


def furnished_starts(root, scene_model, eligible):
    """Choose free-floor interior start proposals in the requested native rooms."""
    import cv2

    root = Path(root)
    directory = root / 'scenes' / scene_model / 'layout'
    instances = cv2.imread(str(directory / 'floor_insseg_0.png'), cv2.IMREAD_GRAYSCALE)
    semantics = cv2.imread(str(directory / 'floor_semseg_0.png'), cv2.IMREAD_GRAYSCALE)
    furnished = cv2.imread(str(directory / 'floor_trav_0.png'), cv2.IMREAD_GRAYSCALE)
    categories = (root / 'metadata' / 'room_categories.txt').read_text().splitlines()
    occurrence = Counter()
    starts = {}
    stride = 4
    # Match SegmentationMap's numbering by traversing instance IDs in order.
    for instance in np.unique(instances):
        if instance == 0:
            continue
        first = int(np.argmax(instances == instance))
        category = categories[semantics.flat[first] - 1]
        room = f'{category}_{occurrence[category]}'
        occurrence[category] += 1
        if room not in eligible:
            continue
        free = (instances[::stride, ::stride] == instance) & (furnished[::stride, ::stride] == 255)
        distance = cv2.distanceTransform(np.pad(free.astype(np.uint8), 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        distance = distance[1:-1, 1:-1]
        clearance = float(distance.max())
        if clearance > 0:
            pixel = np.array(np.unravel_index(distance.argmax(), free.shape)) * stride
            # BaseMap converts row, column to world y, x around the image centre.
            xy = ((pixel - np.array(instances.shape) / 2) * MAP_RESOLUTION_M)[::-1]
            starts[room] = {'position': [*xy.tolist(), .02], 'clearance': clearance}
    return starts


def _ordered_supports(records, registry, starts, preference):
    supports = []
    for name, record in records.items():
        item = record['args']
        category = item.get('category')
        if category not in preference or item.get('visual_only'):
            continue
        room = next((room for room in item.get('in_rooms') or () if room in starts), None)
        if room is None:
            continue
        pose = registry[name]['root_link']
        scale = np.broadcast_to(item.get('scale') or [1., 1., 1.], (3,))
        dimensions = np.asarray(item.get('bounding_box') or scale)
        supports.append({'name': name, 'room': room, 'position': pose['pos'], 'scale': scale,
                         'rank': (preference[category], -float(min(dimensions[:2])),
                                  -float(np.prod(dimensions[:2])), name)})
    first_sites = {}
    for support in sorted(supports, key=lambda item: item['rank']):
        first_sites.setdefault(support['room'], support)
    return list(first_sites.values())


def _pickup_xy(support, object_positions, initial_z):
    centre = np.asarray(support['position'][:2])
    radius = float(np.clip(.14 * min(support['scale'][:2]), .05, .19))
    # The centre and nearby offsets are proposals for native support alignment.
    offsets = np.array([[0., 0.], [1., 0.], [-1., 0.], [0., 1.], [0., -1.],
                        [.7, .7], [.7, -.7], [-.7, .7], [-.7, -.7]])
    candidates = centre + radius * offsets
    support_z = support['position'][2]
    obstacles = object_positions[(object_positions[:, 2] > support_z + .035)
                                 & (object_positions[:, 2] < initial_z + .15), :2]
    if len(obstacles):
        clearance = np.linalg.norm(candidates[:, None] - obstacles, axis=2).min(axis=1)
        earliest_clear = np.flatnonzero(clearance >= .10)
        index = int(earliest_clear[0]) if len(earliest_clear) else int(np.argmax(clearance))
    else:
        index = 0
    return candidates[index].tolist()


def pickup_layout(root, scene_model, pickups, support_categories):
    """Assign the pickup pool across all eligible rooms and choose a furnished floor start."""
    root = Path(root)
    layout = root / 'scenes' / scene_model
    native = json.loads((layout / 'json' / f'{scene_model}_best.json').read_text())
    records = native['objects_info']['init_info']
    registry = native['state']['registry']['object_registry']
    preference = {category: index for index, category in enumerate(support_categories)}
    eligible = {room for record in records.values() if record['args'].get('category') in preference
                for room in record['args'].get('in_rooms') or ()}
    starts = furnished_starts(root, scene_model, eligible)
    selected = _ordered_supports(records, registry, starts, preference)
    if not pickups or not selected:
        raise ValueError(f'Provide pickups and support categories with a furnished room in {scene_model}.')
    first = max(range(len(selected)), key=lambda index: starts[selected[index]['room']]['clearance'])
    selected.insert(0, selected.pop(first))
    start = starts[selected[0]['room']]['position']
    models = _pickup_models(root, pickups, len(selected))

    positions = np.asarray([record['root_link']['pos'] for record in registry.values() if 'root_link' in record])
    sites = []
    for support, (category, model) in zip(selected, models):
        initial_z = support['position'][2] + float(np.clip(.18 * support['scale'][2], .12, .35)) + .10
        xy = _pickup_xy(support, positions, initial_z)
        sites.append({'room': support['room'], 'support': support['name'], 'xy': xy,
                      'initial_z': initial_z, 'category': category, 'model': model,
                      'scale': [1., 1., 1.], 'public_name': category.replace('_', ' ')})
    return {'scene_model': scene_model, 'robot_start': {'position': start, 'orientation': [0., 0., 0., 1.]},
            'sites': sites}
