"""Build the furnished room and site inventory from installed assets.

Run ``python -m generator.scene_inventory --asset-root ASSETS``
from the repository root with OpenCV, SciPy and the standalone OpenUSD asset
reader configured. The default output is
``outputs/inventory/rooms-and-sites.json``. Use ``OMNIGIBSON_DATA_PATH``
to supply the dataset's parent directory when omitting ``--asset-root``.
"""

import argparse
from collections import Counter, defaultdict
import json
from math import atan2, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.ndimage import find_objects

from .behavior_assets import MAP_RESOLUTION_M, asset_root, scene_names


# Native SegmentationMap loads floor 0 with a declared height of zero. Upper
# and lower layouts installed as different scenes each use this same frame.
FLOOR = 0
FLOOR_Z_M = 0.0
APPROACH_RADIUS_M = 1.5
CELL_CIRCUMRADIUS_M = MAP_RESOLUTION_M / sqrt(2)


def _read_map(directory, stem):
    path = directory / f'{stem}_{FLOOR}.png'
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def _world_position(cell, shape):
    xy = ((np.asarray(cell)[::-1] - np.asarray(shape)[::-1] / 2) * MAP_RESOLUTION_M)
    return [*xy.round(6).tolist(), FLOOR_Z_M]


def _map_cell(xy, shape):
    return np.asarray(xy)[::-1] / MAP_RESOLUTION_M + np.asarray(shape) / 2


def _room_labels(labels, semantics, categories):
    occurrences = Counter()
    # Use the first semantic pixel and ascending instance IDs just as
    # SegmentationMap does, keeping rooms that vanish in its runtime resize.
    for label, bounds in enumerate(find_objects(labels), start=1):
        if bounds is None:
            continue
        mask = labels[bounds] == label
        category = categories[int(semantics[bounds].flat[mask.argmax()]) - 1]
        room = f'{category}_{occurrences[category]}'
        occurrences[category] += 1
        yield room, label, bounds, category


def _clearances(free):
    padded = np.pad(free, 1).astype(np.uint8)
    distances = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    # The transform measures distances between cell centres. Subtract the
    # largest centre-to-edge distance of a masked cell to bound a free disk.
    return np.maximum(distances * MAP_RESOLUTION_M - CELL_CIRCUMRADIUS_M, 0)


def _floor_site(kind, identifier, room, cell, shape, clearance, yaw=0.0):
    half_side = float(clearance) / sqrt(2)
    return {'id': identifier, 'kind': kind, 'room': room, 'frame': 'world',
            'position': _world_position(cell, shape), 'yaw_rad': round(yaw, 6),
            'clearance_m': float(clearance), 'half_extents_m': [half_side, half_side, 0.0],
            'evidence': {'map_cell_rc': cell.tolist()}}


def _distance_to_footprint(x, y, footprint):
    x = x - footprint['position'][0]
    y = y - footprint['position'][1]
    c, s = np.cos(footprint['yaw_rad']), np.sin(footprint['yaw_rad'])
    dx = np.maximum(np.abs(c * x + s * y) - footprint['half_extents_m'][0], 0)
    dy = np.maximum(np.abs(-s * x + c * y) - footprint['half_extents_m'][1], 0)
    return np.hypot(dx, dy)


def _clear_approach_path(cell, target, clearances, offset, shape, footprint):
    # Oversample the line at half-cell increments up to the parent footprint.
    steps = int(np.ceil(2 * np.max(np.abs(target - cell)))) + 1
    positions = np.linspace(cell, target, steps)
    if footprint is not None:
        y, x = ((positions + offset - np.asarray(shape) / 2) * MAP_RESOLUTION_M).T
        enters = np.flatnonzero(_distance_to_footprint(x, y, footprint) <= CELL_CIRCUMRADIUS_M)
        if len(enters):
            positions = positions[:enters[0]]
    cells = np.rint(positions).astype(int)
    if np.any(cells < 0) or np.any(cells >= np.asarray(clearances.shape)):
        return False
    return bool(np.all(clearances[cells[:, 0], cells[:, 1]] > 0))


def _approach_site(site, room, clearances, offset, shape):
    opening = site.get('opening', {})
    target_position = opening.get('position', site['position'])
    target = _map_cell(target_position[:2], shape) - offset
    radius_cells = APPROACH_RADIUS_M / MAP_RESOLUTION_M
    lower = np.maximum(np.floor(target - radius_cells).astype(int), 0)
    upper = np.minimum(np.ceil(target + radius_cells).astype(int) + 1, clearances.shape)
    if np.any(upper <= lower):
        return None
    row, col = np.ogrid[lower[0]:upper[0], lower[1]:upper[1]]
    dy, dx = ((row - target[0]) * MAP_RESOLUTION_M, (col - target[1]) * MAP_RESOLUTION_M)
    distance = np.hypot(dx, dy)
    usable = clearances[lower[0]:upper[0], lower[1]:upper[1]]
    footprint = site.get('parent_footprint')
    if footprint is not None:
        x = (col + offset[1] - shape[1] / 2) * MAP_RESOLUTION_M
        y = (row + offset[0] - shape[0] / 2) * MAP_RESOLUTION_M
        usable = np.minimum(usable, _distance_to_footprint(x, y, footprint))
    # Balance map clearance with proximity. Try each azimuth sector so that
    # a blocked approach on one side can still have a clear alternative.
    scores = usable * np.maximum(1 - distance / APPROACH_RADIUS_M, 0)
    normal = site.get('facing_normal_world', opening.get('normal_world', (0., 0., 1.)))
    if normal[0] or normal[1]:
        scores[(dx * normal[0] + dy * normal[1]) <= 0] = 0
    sectors = np.floor((np.arctan2(dy, dx) + np.pi) * (4 / np.pi)).astype(np.uint8) % 8
    candidates = []
    for sector in range(8):
        sector_scores = np.where(sectors == sector, scores, 0)
        index = np.unravel_index(sector_scores.argmax(), scores.shape)
        if sector_scores[index] > 0 and distance[index] > 0:
            candidates.append((float(scores[index]), index))
    for _, index in sorted(candidates, reverse=True):
        cell = lower + np.asarray(index)
        if not _clear_approach_path(cell, target, clearances, offset, shape, footprint):
            continue
        delta_y, delta_x = target - cell
        approach = _floor_site('approach', f'{site["id"]}:approach', room, cell + offset, shape,
                               usable[index], atan2(delta_y, delta_x))
        approach.update(parent=site['parent'], target_site_id=site['id'],
                        target_position=target_position, target_distance_m=float(distance[index]))
        approach['evidence']['target_projection'] = 'parent footprint' if footprint else 'site centre'
        return approach
    return None


def _grow_room_labels(labels, free):
    """Extend room IDs through open, unlabeled cells by four-neighbor distance."""
    free = np.pad(free, 1)
    grown = np.pad(labels, 1)
    grown[~free] = 0
    steps = (-1, 1, -grown.shape[1], grown.shape[1])
    adjacent = cv2.dilate(grown, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    frontier = np.flatnonzero((grown == 0) & free & (adjacent != 0))
    open_cells, values = free.ravel(), grown.ravel()
    values[frontier] = adjacent.ravel()[frontier]
    while frontier.size:
        candidates, sources = [], []
        for step in steps:
            neighbors = frontier + step
            reaches = open_cells[neighbors] & (values[neighbors] == 0)
            # Collect a whole layer before marking it to prevent propagation
            # from favoring the order in which directions are visited.
            candidates.append(neighbors[reaches])
            sources.append(values[frontier[reaches]])
        neighbors = np.concatenate(candidates)
        np.maximum.at(values, neighbors, np.concatenate(sources))
        frontier = np.unique(neighbors)
    return grown[1:-1, 1:-1]


def _passages(labels, opened, names):
    # Huge outdoor maps contain a margin of empty pixels. Keep the crop
    # offset for conversion back to coordinates in the original whole map.
    x, y, width, height = cv2.boundingRect(opened)
    if not width or not height:
        return []
    bounds = np.s_[y:y + height, x:x + width]
    free = opened[bounds] == 255
    grown = _grow_room_labels(labels[bounds], free)
    clearances = _clearances(free)
    edges = {}
    for dr, dc in ((1, 0), (0, 1)):
        first = grown[:height - dr, :width - dc]
        second = grown[dr:, dc:]
        rows, cols = np.nonzero((first != second) & (first != 0) & (second != 0))
        left, right = first[rows, cols], second[rows, cols]
        radii = np.minimum(clearances[rows, cols], clearances[rows + dr, cols + dc])
        for row, col, start, end, radius in zip(rows, cols, left, right, radii):
            key = tuple(sorted((names[start], names[end])))
            width_m = float(2 * radius)
            if key not in edges or width_m > edges[key]['width_m']:
                cell = [y + row + dr / 2, x + col + dc / 2]
                edges[key] = {'rooms': list(key), 'width_m': width_m,
                              'position': _world_position(cell, labels.shape)}
    return [edges[key] for key in sorted(edges)]


def attach_native_objects(rooms, scene_data, labels, semantics, categories):
    """Index the original furnished object identities used for anchor and category roles."""
    registry = scene_data['state']['registry']['object_registry']
    metric_names = {room['label']: name for name, room in rooms.items()}
    resolution = .10
    size = int(labels.shape[0] * MAP_RESOLUTION_M / resolution)
    coarse = cv2.resize(labels, (size, size), interpolation=cv2.INTER_NEAREST)
    semantic = cv2.resize(semantics, (size, size), interpolation=cv2.INTER_NEAREST)
    native_names = {label: name for name, label, *_ in _room_labels(coarse, semantic, categories)}
    bounds = {site['parent']: site['parent_bounds_xy_m'] for room in rooms.values() for site in room['sites']
              if 'parent_bounds_xy_m' in site}
    def projected(xy, image, cell_m, mapping):
        i, j = (np.asarray(xy)[::-1] / cell_m + np.asarray(image.shape) / 2).astype(int)
        return mapping.get(int(image[i, j])) if 0 <= i < image.shape[0] and 0 <= j < image.shape[1] else None
    for room in rooms.values():
        room['native_objects'] = []
    for name, record in scene_data['objects_info']['init_info'].items():
        args = record['args']
        pose = registry.get(name, {}).get('root_link')
        if pose is None:
            continue
        xy = np.mean(bounds[name], axis=0).tolist() if name in bounds else pose['pos'][:2]
        item = {'name': name, 'centre_xy': xy, 'runtime_room': projected(xy, coarse, resolution, native_names),
                'map_room': projected(xy, labels, MAP_RESOLUTION_M, metric_names),
                'category': args.get('category'), 'model': args.get('model'),
                'position': pose['pos'], 'orientation': pose['ori'], 'fixed_base': bool(args.get('fixed_base'))}
        for room in args.get('in_rooms') or ():
            if room in rooms:
                rooms[room]['native_objects'].append(item)


def _scene_inventory(root, scene_name, categories):
    from .site_geometry import furniture_sites

    directory = root / 'scenes' / scene_name
    layout = directory / 'layout'
    labels = _read_map(layout, 'floor_insseg')
    semantics = _read_map(layout, 'floor_semseg')
    room_labels = list(_room_labels(labels, semantics, categories))
    rooms_by_label = {label: room for room, label, *_ in room_labels}
    scene_data = json.loads((directory / 'json' / f'{scene_name}_best.json').read_text())
    sites_by_room = defaultdict(list)
    unassigned = 0
    named_rooms = set(rooms_by_label.values())
    for site in furniture_sites(root, scene_name, scene_data):
        room = site['room']
        if room not in named_rooms:
            cell = np.rint(_map_cell(site['position'][:2], labels.shape)).astype(int)
            room = (rooms_by_label.get(labels[tuple(cell)])
                    if np.all(cell >= 0) and np.all(cell < labels.shape) else None)
            if room is None:
                unassigned += 1
                continue
            site = {**site, 'room': room}
        sites_by_room[room].append(site)

    rooms = {}
    furnished = _read_map(layout, 'floor_trav')
    for room, label, bounds, category in room_labels:
        mask = labels[bounds] == label
        free = mask & (furnished[bounds] == 255)
        free_count = np.count_nonzero(free)
        sites = []
        if free_count:
            offset = np.array([axis.start for axis in bounds])
            clearances = _clearances(free)
            peak = np.unravel_index(clearances.argmax(), clearances.shape)
            sites.append(_floor_site('standing', f'{room}:standing', room, np.asarray(peak) + offset,
                                     labels.shape, clearances[peak]))
        for site in sites_by_room[room]:
            approach = _approach_site(site, room, clearances, offset, labels.shape) if free_count else None
            sites.append({**site, 'frame': 'world', 'approach_site_id': approach['id'] if approach else None})
            if approach is not None:
                sites.append(approach)
        rooms[room] = {'floor': FLOOR, 'label': label, 'category': category,
                       'area_m2': round(np.count_nonzero(mask) * MAP_RESOLUTION_M**2, 4),
                       'free_area_m2': round(free_count * MAP_RESOLUTION_M**2, 4),
                       'connected_rooms': [], 'sites': sites}
    del furnished
    attach_native_objects(rooms, scene_data, labels, semantics, categories)
    passages = []
    if len(rooms) > 1:
        passages = _passages(labels, _read_map(layout, 'floor_trav_open_door'), rooms_by_label)
    for passage in passages:
        first, second = passage['rooms']
        rooms[first]['connected_rooms'].append(second)
        rooms[second]['connected_rooms'].append(first)
    return {'map_shape_rc': list(labels.shape), 'map_floor_z_m': FLOOR_Z_M,
            'rooms': rooms, 'passages': passages, 'unassigned_furniture_sites': unassigned}


def build_inventory(root, *, progress=False):
    """Return room, passage and site records for every furnished layout."""
    root = Path(root)
    categories = (root / 'metadata' / 'room_categories.txt').read_text().splitlines()
    names = scene_names(root)
    scenes = {}
    for index, name in enumerate(names, start=1):
        scenes[name] = _scene_inventory(root, name, categories)
        if progress and (index % 10 == 0 or index == len(names)):
            print(f'Inventoried {index}/{len(names)} scenes. Latest scene {name}.', flush=True)
    return {'schema_version': 1, 'frame': 'world',
            'map_resolution_m': MAP_RESOLUTION_M,
            'map_axes': 'Rows increase world Y and columns increase world X from the image centre.',
            'site_axes': 'Positions are world XYZ in metres. Positive yaw turns local X toward world Y.',
            'standing_region': 'A free disk inside the labelled room at its highest-clearance cell.',
            'approach_region': 'A nearby clear disk with a furnished-map line to the target projection '
                               'on its outward-facing side when a horizontal normal is available.',
            'approach_search_radius_m': APPROACH_RADIUS_M,
            'scenes': scenes}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--asset-root', type=Path, help='Installed behavior-1k-assets directory')
    parser.add_argument('--output', type=Path, default=Path('outputs/inventory/rooms-and-sites.json'))
    args = parser.parse_args(argv)
    cv2.setNumThreads(2)
    inventory = build_inventory(args.asset_root or asset_root(), progress=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        staging_path = Path(directory) / args.output.name
        with staging_path.open('w', encoding='utf-8') as output:
            json.dump(inventory, output, indent=2, allow_nan=False)
            output.write('\n')
        staging_path.replace(args.output)
    scenes = inventory['scenes'].values()
    rooms = [room for scene in scenes for room in scene['rooms'].values()]
    counts = Counter(site['kind'] for room in rooms for site in room['sites'])
    print(f'Wrote {args.output} with {len(scenes)} scenes, {len(rooms)} rooms and {dict(sorted(counts.items()))} sites.')


if __name__ == '__main__':
    main()
