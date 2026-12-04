"""Bind observable package, resident and drawer evidence to sites.

Run via ``worldleague template-prepare``.
"""

from itertools import combinations

import numpy as np

from .benchmark_choices import room_function, support_arrangement
from .collection import choose, reachable_rooms
from .scene_workspace import make_base, region_slot, start_pose, world_half_xy
from .memory import _has_emitter, _loadable_models


MODULE = 'worldleague.adapters.inventory_navigation_inspection'
PACKAGE = ('package', 'box_of_crackers', 'box_of_tissues', 'butter_package')
RECEIVER = ('tray', 'basket', 'storage_basket', 'baking_pan')
# The existing underside marker is 35 mm square and must stay within the package footprint.
PACKAGE_LIMITS = (.075, .063, .042)
UNDERSIDE_MARK_SIDE_M = .035


def _drawer(site):
    if site['kind'] != 'interior' or not site['evidence'].get('support_prim'):
        return None
    return next((joint for joint in site['opening']['joints'] if joint['kind'] == 'prismatic'
                 and joint['open_direction'] > 0), None)


def _usable(rooms):
    return {site['id']: site for room in rooms.values() for site in room['sites'] if site.get('approach_site_id')}


def _description(role_sites, room):
    objects = {site['parent']: site for site in role_sites.values()}
    return room_function(room) + ' / ' + support_arrangement({r: s['parent'] for r, s in role_sites.items()}, objects)


def choices(spec, scene, rooms, models):
    sites = _usable(rooms)
    adjacency = {name: room['connected_rooms'] for name, room in rooms.items()}
    package_available = bool(_marked_package_models(models))
    drawer_available = bool(_asset_candidates(models, PACKAGE)) and bool(_asset_candidates(models, RECEIVER))
    resident_available = all(_asset_candidates(models, roles) for roles in (
        ('apple', 'lemon'), ('butter', 'butter_package'), ('bar_soap', 'lemon')))
    boards, cabinets = [], []
    for site in sites.values():
        width, depth = world_half_xy(site)
        if site['kind'] == 'surface' and width >= .15 and depth >= .13:
            if site['position'][2] < .30:
                continue
            boards.append(site)
            if package_available and width >= .22 and depth >= .19:
                for branch in ('mark_accept', 'mark_replace'):
                    yield {'branch': branch, 'room': site['room'], 'sites': [site['id']],
                           'workspace': _description({'delivery': site, 'quarantine': site}, site['room']),
                           'calibration': 'underside_package_mark'}
        if (resident_available and site['kind'] == 'interior' and 'fridge' in site['category']
                and site['opening']['requires_opening'] and site['half_extents_m'][2] >= .025
                and width >= .12 and depth >= .11):
            cabinets.append(site)
    for a, b in combinations(cabinets, 2):
        if a['parent'] == b['parent'] or b['room'] not in reachable_rooms(adjacency, a['room']):
            continue
        for board in boards:
            if board['room'] not in (a['room'], b['room']) or board['parent'] in (a['parent'], b['parent']):
                continue
            yield {'branch': 'resident_delivery', 'room': board['room'],
                   'sites': [a['id'], b['id'], board['id']], 'calibration': 'refrigerator_resident',
                   'workspace': _description({'unit_a': a, 'unit_b': b}, board['room'])}
    for site in sites.values() if drawer_available else ():
        if not _drawer(site) or min(world_half_xy(site)) < .09 or 2 * site['half_extents_m'][2] < .045:
            continue
        for board in boards:
            if board['room'] == site['room'] and board['parent'] != site['parent']:
                yield {'branch': 'drawer_mark_match', 'room': site['room'], 'sites': [site['id'], board['id']],
                       'calibration': 'native_prismatic_drawer',
                       'workspace': _description({'inspection': site, 'destination': board}, site['room'])}


def _asset_candidates(models, categories):
    return [row for category in categories for row in _loadable_models(models, category)
            if row['dimensions_m'] and row['dimensions_m'][2] >= .025]


def _asset(models, categories, rng):
    return choose(rng, _asset_candidates(models, categories))


def _sized_geometry(model, limit):
    if not _has_emitter(model):
        return {'size': list(limit)}
    native_size = model['dimensions_m']
    uniform = min(maximum / native for maximum, native in zip(limit, native_size))
    return {'scale': [uniform] * 3, 'size': [uniform * native for native in native_size]}


def _marked_package_models(models):
    return [row for row in _asset_candidates(models, PACKAGE)
            if min(_sized_geometry(row, PACKAGE_LIMITS)['size'][:2]) >= UNDERSIDE_MARK_SIDE_M]


def _object(name, model, size, slot, **data):
    return {'name': name, 'category': model['category'], 'model': model['model'], 'slot': slot,
            **_sized_geometry(model, size), **data}


def _package(spec, site, models, rng, branch):
    model = choose(rng, _marked_package_models(models))
    x, y, z = site['position']
    hx, hy = world_half_xy(site)
    slots = [region_slot(site, (x + a * hx * .5, y + b * hy * .5), (.45 * hx, .45 * hy))
             for a, b in ((-1, -1), (-1, 1), (1, -1), (1, 1))]
    size = [float(rng.uniform(PACKAGE_LIMITS[0], .095)), *PACKAGE_LIMITS[1:]]
    objects = [_object(f'item_{i + 1:02d}', model, size, i, package=True) for i in range(2)]
    defective = branch == 'mark_replace'
    condition = {'defective': defective}
    contract = {'selected': 'item_01', 'spares': ['item_02'], 'compatible': ['item_02'], 'defective': defective}
    regions = {'inspection': 0, 'supply': 1, 'delivery': 2, 'quarantine': 3}
    objective = ('Inspect the underside of the package in the inspection zone. Deliver it to the delivery zone '
                 'if the mark is green. If the mark is red, quarantine it and deliver the spare from supply.')
    return 'H1', slots, objects, regions, condition, contract, objective, {}


def _resident_setup(sites, models, rng):
    first, second, work = sites
    sizes = [world_half_xy(first), world_half_xy(second)]
    minimum = np.min(sizes, axis=0)
    height = min(2 * first['half_extents_m'][2], 2 * second['half_extents_m'][2])
    kinds = [_asset(models, categories, rng) for categories in (
        ('apple', 'lemon'), ('butter', 'butter_package'), ('bar_soap', 'lemon'))]
    a, b = first['parent'], second['parent']
    eligible = choose(rng, [a, b])
    contents = {a: 'item_02' if eligible == a else 'item_03', b: 'item_02' if eligible == b else 'item_03'}
    places = {item: i for i, item in enumerate(contents.values())}
    size = [float(min(.08, .65 * minimum[0])), float(min(.065, .65 * minimum[1])), float(min(height * .52, .045))]
    slots = [region_slot(site) for site in sites]
    objects = [_object('item_01', kinds[0], size, 2), *[
        _object(name, model, size, places[name], offset=[float(-minimum[0] / 2), 0.])
        for name, model in zip(('item_02', 'item_03'), kinds[1:])]]
    regions = {a: 0, b: 1, 'supply': 2}
    contract = {'payload': 'item_01', 'content_by_unit': contents,
                'eligible_content': ['item_02'], 'require_closed': True}
    objective = ('Inspect the refrigerators and put the fruit from the supply zone inside the one that holds butter. '
                 'Keep both resident items in their original refrigerators and close the refrigerators after delivery.')
    return 'M3', slots, objects, regions, {'eligible_unit': eligible}, contract, objective, {}


def _drawer_setup(spec, scene, sites, models, rng, start):
    from common.scene_assets import DRAWER_COLORS as COLORS, DRAWER_PROTOTYPE as PROTOTYPE

    cabinet, board = sites
    joint = _drawer(cabinet)
    model, bin_model = _asset(models, PACKAGE, rng), _asset(models, RECEIVER, rng)
    hx, hy = world_half_xy(cabinet)
    receiver = _object('drawer_receiving_bin', bin_model, [.26, .23, .065], 1, fixed=True)
    receiver_half = np.asarray(receiver['size'][:2]) / 2
    inner_half = np.minimum([.095, .08], receiver_half - .01)
    limits = [min(.075, .72 * hx, 2 * inner_half[0]), min(.065, .70 * hy, 2 * inner_half[1]),
              min(.04, cabinet['half_extents_m'][2] * .9)]
    x, y, z = board['position']
    ox, oy, oz = cabinet['position']
    names = ['item_01', 'item_02']
    objects = [_object(name, model, list(map(float, limits)), 0) for name in names] + [receiver]
    candidate_size = objects[0]['size']
    slots = [region_slot(cabinet), region_slot(board)]
    rows = []
    for item in objects:
        position = [x, y, z + .06] if item.get('fixed') else [ox, oy, oz + .30]
        dimensions = {'scale': item['scale']} if 'scale' in item else {'bounding_box': item['size']}
        rows.append({'type': 'DatasetObject', 'name': item['name'], 'category': item['category'], 'model': item['model'],
                     'position': position, **dimensions, 'fixed_base': item.get('fixed', False),
                     'visual_only': False, 'orientation': [0., 0., 0., 1.]})
    colors = list(COLORS)
    rng.shuffle(colors)
    marks = dict(zip(names, colors))
    mark = choose(rng, colors)
    order = names.copy()
    rng.shuffle(order)
    jitter = min(spec['drawer_slot_jitter_m'], max(0., .4 * hx - candidate_size[0] / 2))
    offsets = [[sign * hx * .52 + float(rng.uniform(-jitter, jitter)), 0.] for sign in (-1, 1)]
    condition = {'candidate_size_m': candidate_size, 'marks': marks, 'bin_mark': mark,
                 'slot_order': order, 'slot_offsets_xy_m': offsets}
    contract = {'candidates': names, 'selected': next(name for name in names if marks[name] == mark),
                'bin_marker': 'drawer_receiving_bin'}
    extra = {'drawer': {'cabinet': cabinet['parent'], 'joint': joint['name'],
                       'floor_mesh': cabinet['evidence']['support_prim'].rsplit('/', 1)[-1]},
             'bin': {'support': board['parent'], 'support_xy': [x, y], 'inner_half_xy_m': inner_half.tolist(),
                     'swatch_offset_xy_m': [0., float(min(.09, receiver_half[1] - .026))]},
             'layout': {'scene_model': scene, 'rooms': [cabinet['room']], 'robot_start': start, 'objects': rows}}
    objective = ('Compare the sample mark on the receiving bin with the marks inside the drawer. '
                 'Open the drawer, place the matching package in the bin, and leave the other package in the drawer.')
    return PROTOTYPE, slots, objects, {}, condition, contract, objective, extra


def build(spec, scene, rooms, choice, models, rng, alias):
    by_id = _usable(rooms)
    sites = [by_id[identifier] for identifier in choice['sites']]
    work = sites[-1]
    approach = next(site for site in rooms[work['room']]['sites'] if site['id'] == work['approach_site_id'])
    start = start_pose(approach)
    branch = choice['branch']
    if branch in ('mark_accept', 'mark_replace'):
        setup = _package(spec, work, models, rng, branch)
    elif branch == 'resident_delivery':
        setup = _resident_setup(sites, models, rng)
    else:
        setup = _drawer_setup(spec, scene, sites, models, rng, start)
    prototype, slots, objects, regions, condition, contract, objective, extra = setup
    loaded_rooms = {site['room'] for site in sites}
    if len(loaded_rooms) > 1:
        loaded_rooms = reachable_rooms({name: entry['connected_rooms'] for name, entry in rooms.items()}, work['room'])
    params = {'prototype': prototype, 'contract': contract, 'condition': condition, 'scene_model': scene,
              'fixture': work['parent'], 'room': work['room'], 'rooms': sorted(loaded_rooms),
              'placement_slots': slots, 'robot_start': start, 'objects': objects, 'regions': regions, **extra}
    bindings = {obj['name']: {k: obj[k] for k in ('name', 'category', 'model')} for obj in objects}
    bindings.update({site['parent']: {'name': site['parent'], 'category': site['category'], 'model': site['model']}
                     for site in sites})
    base = make_base(spec, scene, work['room'], alias, start, objective=objective,
                     success='Use the inspected evidence to complete the corresponding delivery and preserve the other items.',
                     bindings=bindings, module=MODULE, operation=prototype, parameters=params,
                     defaults={'max_steps': 150})
    return base, {'branch': branch, 'contract': contract, 'condition': condition,
                  'drawer': extra.get('drawer')}, None


def probe(session, task, choice):
    p = task.definition.private.evaluation.parameters
    registry = session.env.scene.object_registry
    if p['prototype'] == 'D2_DRAWER_MATCH':
        from worldleague.candidates.drawer_match import fixture_facts

        measured = fixture_facts(session, task)
        supported = measured['initial_joint']['closed'] and all(measured['start_items_in_storage'].values())
        return {'supported': bool(supported), **measured}
    if p['prototype'] == 'M3':
        from omnigibson.object_states import Inside, Open

        units = {unit: registry('name', unit) for unit in p['contract']['content_by_unit']}
        inside = {unit: bool(registry('name', name).states[Inside].get_value(units[unit]))
                  for unit, name in p['contract']['content_by_unit'].items()}
        closed = {unit: not bool(obj.states[Open].get_value()) for unit, obj in units.items()}
        return {'supported': all(inside.values()) and all(closed.values()), 'inside': inside, 'closed': closed}

    from pxr import UsdGeom

    root = registry('name', 'item_01').root_link.prim_path
    prim = session.pipeline.og.sim.stage.GetPrimAtPath(str(root) + '/candidate_evidence/pip_0')
    colors = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get() if prim.IsValid() else []
    mark = list(colors[0]) if colors else None
    matches = mark is not None and bool((mark[0] > mark[1]) == p['condition']['defective'])
    return {'supported': matches, 'underside_mark_rgb': mark}


def example(spec, outcome):
    branch, contract = outcome['branch'], outcome['contract']
    if branch in ('mark_accept', 'mark_replace'):
        rows = [{'action': 'inspect_underside', 'object': contract['selected']}]
        if contract['defective']:
            rows.append({'action': 'place_and_release', 'object': contract['selected'], 'destination': 'quarantine'})
        return rows + [{'action': 'place_and_release', 'object': contract['spares'][0] if contract['defective']
                        else contract['selected'], 'destination': 'delivery'}]
    if branch == 'resident_delivery':
        units = list(contract['content_by_unit'])
        return [{'action': 'inspect_contents', 'object': unit} for unit in units] + [
            {'action': 'place_and_release', 'object': contract['payload'],
             'destination': outcome['condition']['eligible_unit']}] + [
            {'action': 'close', 'object': unit} for unit in units]
    drawer = outcome['drawer']
    return [{'action': 'inspect_sample', 'object': contract['bin_marker']},
            {'action': 'open_drawer', 'object': drawer['cabinet'], 'joint': drawer['joint']},
            {'action': 'inspect_exposed_marks', 'objects': contract['candidates']},
            {'action': 'place_and_release', 'object': contract['selected'], 'destination': contract['bin_marker']}]
