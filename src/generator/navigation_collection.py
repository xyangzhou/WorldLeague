"""Bind collection roles to room and pickup inventories.

Use through ``worldleague template-prepare``.
"""

from collections import OrderedDict, defaultdict
from itertools import combinations, combinations_with_replacement
import math

import numpy as np

from .benchmark_choices import room_function, route_choices, surface
from .collection import choose, reachable_rooms
from .scene_workspace import make_base, start_pose


MODULE = 'worldleague.adapters.wia_room_collection'
PLATE = {'name': 'collection_plate', 'category': 'tray', 'model': 'gsxbym',
         'usable_bounds_local_m': [[-.147, -.21, -.0049], [.147, .21, .17]],
         'right_eef_position_base_m': [.4, -.25, .8], 'rim_axis': 'y', 'rim_penetration_m': .025}
DECK = np.ptp(np.asarray(PLATE['usable_bounds_local_m']), axis=0)
SEARCH_SUPPORTS = {'coffee_table', 'breakfast_table', 'dining_table', 'side_table', 'console_table',
                   'end_table', 'pedestal_table', 'kitchen_table', 'commercial_kitchen_table', 'desk',
                   'office_desk', 'countertop', 'nightstand', 'shelf', 'shelving_unit', 'display_shelf',
                   'display_case', 'grocery_shelf', 'bottom_cabinet', 'counter'}
_DOMAINS = OrderedDict()


def _projection(site, dimensions, scale):
    width, depth, height = dimensions * scale
    x, y = np.asarray(site['half_extents_m'][:2]) * 2
    clearance = site.get('headroom_m')
    if clearance is not None and height > clearance:
        return ()
    return tuple(angle for angle, a, b in ((0., width, depth), (math.pi / 2, depth, width))
                 if a <= x and b <= y)


def _tray_items(models, scale):
    available = []
    for category, candidates in models.items():
        for model in candidates:
            if model['native_type'] != 'rigid' or not model.get('dimensions_m') or category == PLATE['category']:
                continue
            dimensions = np.asarray(model['dimensions_m'])
            if np.all(np.r_[np.sort(dimensions[:2]), dimensions[2]] * scale <= DECK):
                available.append((category, model, dimensions))
    return available


def _collection_domain(spec, scene_name, rooms, models):
    key = (spec['id'], scene_name, id(rooms), id(models), tuple(spec['scale_factor']),
           tuple(spec.get('support_categories', ())))
    if key in _DOMAINS:
        _DOMAINS.move_to_end(key)
        return _DOMAINS[key][2]
    domain = _prepare_collection_domain(spec, rooms, models)
    _DOMAINS[key] = (rooms, models, domain)
    if len(_DOMAINS) > 128:
        _DOMAINS.popitem(last=False)
    return domain


def _prepare_collection_domain(spec, rooms, models):
    ordered = spec['id'] == 'd1-ordered-room-pickup'
    wanted = set(spec['support_categories']) if ordered else SEARCH_SUPPORTS
    absent = set() if ordered else {
        item['category'] for room in rooms.values() for item in room.get('native_objects', ())}
    scale = max(spec['scale_factor'])
    items = [item for item in _tray_items(models, scale) if item[0] not in absent]
    dims = np.asarray([item[2] for item in items]).reshape(-1, 3) * scale
    starts, sites, adjacency = {}, {}, {}
    for room, entry in rooms.items():
        adjacency[room] = entry['connected_rooms']
        if start := next((site for site in entry['sites'] if site['kind'] == 'standing'), None):
            starts[room] = {**start_pose(start), 'room': room}
        rows = []
        for site in entry['sites']:
            if site['kind'] != 'surface' or site['category'] not in wanted or not site.get('approach_site_id'):
                continue
            x, y = np.asarray(site['half_extents_m'][:2]) * 2
            mask = ((dims[:, 0] <= x) & (dims[:, 1] <= y)) | ((dims[:, 1] <= x) & (dims[:, 0] <= y))
            if site.get('headroom_m') is not None:
                mask &= dims[:, 2] <= site['headroom_m']
            allowed = np.flatnonzero(mask)
            if allowed.size:
                rows.append({'object': {'support': site['parent']}, 'site': site, 'indices': allowed,
                             'categories': {items[i][0] for i in allowed}})
        if rows:
            sites[room] = rows
    groups, visited = [], set()
    for start in starts:
        if start in visited:
            continue
        connected = reachable_rooms(adjacency, start)
        visited.update(connected)
        groups.append({'rooms': sorted(connected.intersection(sites)),
                       'starts': [starts[room] for room in sorted(connected.intersection(starts))]})
    return {'linked_routes': groups, 'sites': sites, 'items': items, 'adjacency': adjacency}


def ordered_choices(spec, scene, rooms, models, alternatives=()):
    """Prune only the matching ordered stop patterns using the shared comparator."""
    domain = _collection_domain(spec, scene, rooms, models)
    options = route_choices(domain, domain['adjacency'], alternatives)
    for option in options:
        yield {'branch': option['name'], 'workspace': option['axes']['layout'], 'room': option['site'],
               'calibration': 'right_hand_tray', **option['selection']}


def _search_groups(domain, route_group):
    grouped = defaultdict(list)
    for room in domain['linked_routes'][route_group]['rooms']:
        for item in domain['sites'][room]:
            key = (room_function(room), surface(item['site']['parent']))
            grouped[key].append(item)
    return grouped


def search_choices(spec, scene, rooms, models):
    domain = _collection_domain(spec, scene, rooms, models)
    minimum, maximum = spec['target_count']
    for group, component in enumerate(domain['linked_routes']):
        grouped = _search_groups(domain, group)
        keys = sorted(grouped)
        stock = {key: defaultdict(set) for key in keys}
        for key, rows in grouped.items():
            for entry in rows:
                for category in entry['categories']:
                    stock[key][category].add(entry['site']['parent'])
        for count in range(minimum, maximum + 1):
            for pattern in combinations_with_replacement(keys, count):
                required = {key: pattern.count(key) for key in set(pattern)}
                categories = set.intersection(*(set(stock[key]) for key in required))
                feasible_categories = [category for category in sorted(categories) if all(
                    len(set.union(*(stock[key][category] for key in subset))) >= len(subset)
                    for n in range(1, count + 1) for subset in combinations(pattern, n))]
                if feasible_categories:
                    description = 'search ' + ' | '.join(f'{r}/{s}' for r, s in sorted(required))
                    yield {'branch': 'category_collection', 'workspace': description,
                           'room': component['starts'][0]['room'], 'calibration': 'right_hand_tray',
                           'route_group': group, 'site_pattern': [list(key) for key in pattern],
                           'categories': feasible_categories}


def _ordered_sites(domain, group, choice, rng):
    order = list(choice['route_prefix'])
    available = [room for room in group['rooms'] if room not in order]
    count = choice['route_length'] - len(order)
    order.extend(available[i] for i in rng.choice(len(available), size=count, replace=False))
    return [choose(rng, [domain['sites'][room][i] for i in choice.get('site_indices', {}).get(
        room, range(len(domain['sites'][room])))]) for room in order]


def _search_sites(domain, choice, rng):
    grouped = _search_groups(domain, choice['route_group'])
    pattern = [tuple(key) for key in choice['site_pattern']]
    category = choose(rng, choice['categories'])
    candidates = [[row for row in grouped[key] if category in row['categories']] for key in pattern]
    for rows in candidates:
        rng.shuffle(rows)

    def match(index, used):
        if index == len(candidates):
            return []
        for row in candidates[index]:
            parent = row['site']['parent']
            if parent in used:
                continue
            result = match(index + 1, used | {parent})
            if result is not None:
                return [row, *result]
        return None

    return match(0, set()), category


def _pickups(spec, selected, items, category, rng):
    objects = []
    for index, entry in enumerate(selected, 1):
        site = entry['site']
        choices = [items[i] for i in entry['indices'] if category is None or items[i][0] == category]
        kind, model, extent = choose(rng, choices)
        scale = float(rng.uniform(*spec['scale_factor']))
        turn = choose(rng, _projection(site, extent, scale))
        yaw = site['yaw_rad'] + turn
        # The sampled centre and full footprint lie inside the measured patch.
        size = extent * scale
        half = np.asarray(site['half_extents_m'][:2]) - (size[[1, 0]] if turn else size[:2]) / 2
        local_x, local_y = rng.uniform(-np.maximum(half, 0), np.maximum(half, 0))
        c, s = math.cos(site['yaw_rad']), math.sin(site['yaw_rad'])
        x, y, z = site['position']
        objects.append({'name': f'pickup_{index}', 'role': 'target', 'room': site['room'],
                        'category': kind, 'model': model['model'], 'public_name': kind.replace('_', ' '),
                        'support': site['parent'], 'site_id': site['id'], 'scale': [scale] * 3,
                        'position': [float(x + c * local_x - s * local_y), float(y + s * local_x + c * local_y),
                                     float(z + size[2] / 2 + .10)],
                        'orientation': [0., 0., math.sin(yaw / 2), math.cos(yaw / 2)],
                        'pickup_xy_policy': 'preserve_authored_v1', 'support_surface_mode': 'native_ray'})
    return objects


def build(spec, scene, rooms, choice, models, rng, alias):
    domain = _collection_domain(spec, scene, rooms, models)
    group = domain['linked_routes'][choice['route_group']]
    ordered = choice['branch'] == 'ordered_pickup'
    if ordered:
        selected, category = _ordered_sites(domain, group, choice, rng), None
    else:
        selected, category = _search_sites(domain, choice, rng)
    objects = _pickups(spec, selected, domain['items'], category, rng)
    start = choose(rng, group['starts'])
    scope = list(dict.fromkeys(obj['room'] for obj in objects))
    targets = [obj['name'] for obj in objects]
    layout = {'scene_model': scene, 'robot_start': {k: start[k] for k in ('position', 'orientation')},
              'route': scope if ordered else [], 'added_inventory': objects, 'native_inventory': [],
              'plate': PLATE}
    params = {'revision': 'wia_room_collection_v1', 'layout': layout, 'plate': PLATE, 'targets': targets,
              'distractors': [], 'terminal_dwell_s': .5, 'maximum_relative_speed_m_s': .05,
              'maximum_plate_tilt_deg': 12., 'maximum_plate_speed_m_s': .10,
              'maximum_plate_angular_speed_rad_s': .25}
    rooms_text = ', then '.join(room.replace('_', ' ') for room in scope)
    if ordered:
        stops = ', then '.join(f'the {obj["public_name"]} in {obj["room"].replace("_", " ")}' for obj in objects)
        objective = f'Visit {rooms_text} in that order. Pick up {stops} in the same order.'
        operation = 'visit_rooms_and_collect_on_right_hand_tray'
    else:
        rooms_text = ' and '.join(room.replace('_', ' ') for room in scope)
        objective = f'Search {rooms_text} and collect every object of the {category.replace("_", " ")} category.'
        operation = 'search_and_collect_on_right_hand_tray'
    objective += ' Use your left hand to place the objects on the tray held in your right hand.'
    bindings = {row['name']: {k: row[k] for k in ('name', 'category', 'model')} for row in [*objects, PLATE]}
    base = make_base(spec, scene, start['room'], alias, start, objective=objective, module=MODULE,
                     success='Complete the specified pickups and release every target on the steady right-hand tray.',
                     bindings=bindings, operation=operation, parameters=params, source_room='full_scene',
                     defaults={'max_steps': max(120, 75 * len(objects))})
    return base, {'targets': objects, 'scope': scope, 'ordered': ordered, 'tray': PLATE['name']}, None


def probe(session, task, choice):
    from worldleague.adapters import wia_room_collection as adapter

    p = task.definition.private.evaluation.parameters
    tray = getattr(session, 'wia_room_collection_initialization', {})
    positions = {row['name']: adapter._region(session, adapter._object(session, row).get_position_orientation()[0])
                 for row in p['layout']['added_inventory']}
    matching = all(positions[row['name']] == row['room'] for row in p['layout']['added_inventory'])
    return {'supported': bool(tray.get('accepted') and matching), 'tray_grasp_accepted': bool(tray.get('accepted')),
            'measured_pickup_rooms': positions, 'rooms_match': matching}


def example(spec, outcome):
    rows = []
    for room in outcome['scope']:
        rows.append({'action': 'visit_room' if outcome['ordered'] else 'search_room', 'room': room})
        for item in outcome['targets']:
            if item['room'] == room:
                rows.extend([{'action': 'pick', 'object': item['name'], 'hand': 'left'},
                             {'action': 'place_and_release', 'object': item['name'], 'destination': outcome['tray']}])
    rows.append({'action': 'hold_steady', 'object': outcome['tray'], 'hand': 'right'})
    return rows
