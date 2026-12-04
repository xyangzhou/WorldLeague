"""Author native passage, sorting, fit and tray fixtures from inventories.

Use the public constructor and probe in ``generator.dynamics``.
"""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from . import dynamics as native
from .benchmark_choices import room_function, support_arrangement, surface
from .geometry import _disjoint_xy, _rotated_bounds


CUBBY_COLOR = [.43, .51, .58, 1.]
COMPARTMENT_COLORS = ([.22, .47, .74, 1.], [.76, .47, .12, 1.], [.28, .58, .37, 1.])
COMPARTMENT_NAMES = ('blue', 'amber', 'green')
WALL_M = .014
DIMENSION_SCORING = {
    'minimum_lift_m': None, 'manipulation_revision': 'final_state_v1', 'stability_duration_s': 1.,
    'maximum_linear_speed_m_s': .02, 'maximum_angular_speed_rad_s': .1, 'max_sample_gap_s': .1,
    'fixture_position_tolerance_m': .02, 'fixture_angle_tolerance_rad': math.radians(5),
    'dimension_relative_tolerance': .03, 'aperture_clearance_margin_m': .003,
    'aperture_floor_contact_tolerance_m': .004, 'minimum_assignment_gap_m': .015,
}
RECIPE_SITES = {
    'aperture': (.34, .19), 'intrinsic_sort': (.34, .36), 'contained_reset': (.13, .13),
    'partial_fit': (.25, .37), 'tray_relation': (.31, .38),
}


def _records(models, pool):
    return [row for row in native._rigid(models, pool) if row.get('movable_joints', 0) == 0]


def _vessels(models):
    return [row for row in _records(models, native.OPEN_VESSELS) if row.get('interiors')]


def _draw(pool, rng):
    return pool[int(rng.integers(len(pool)))]


def _size(asset):
    return np.ptp(asset['bounds'], axis=0)


def _description(asset):
    return asset['category'].replace('_', ' ')


def _aabb_at(asset, xy):
    half = _size(asset)[:2] / 2
    return np.array([np.asarray(xy) - half, np.asarray(xy) + half])


def _fits(box, support, margin):
    return bool(np.all(box[0] >= support[0] + margin) and np.all(box[1] <= support[1] - margin))


def _surface_height(site, needed):
    headroom = site.get('headroom_m')
    return headroom is None or headroom >= needed


def _quick_pool(spec, models):
    recipe = spec['recipe']
    if recipe == 'aperture':
        board = bool(spec['pickup_fixture_roles'])
        return _records(models, native.BOARD_FAMILIES) if board else native._cartons(models)
    if recipe in ('contained_reset', 'partial_fit'):
        return _vessels(models)
    if recipe == 'tray_relation':
        return _records(models, native.TRAY_FAMILIES)
    return _records(models, native.BOARD_FAMILIES + native.TRAY_FAMILIES) + native._cartons(models)


def choices(spec, scene_name, rooms, models):
    del scene_name
    recipe = spec['recipe']
    if not _quick_pool(spec, models):
        return
    for room, site in native._surface_sites(rooms):
        box = native._axis_box(site)
        minimum = np.asarray(RECIPE_SITES[recipe])
        if recipe in ('partial_fit', 'tray_relation'):
            available = np.sort(box[1] - box[0])
        else:
            available = box[1] - box[0]
        if np.any(available < minimum):
            continue
        site_type = surface(site['category'])
        for branch in native.BRANCHES[spec['id']]:
            if recipe == 'aperture':
                pickup = 'separate pickup stand' if spec['pickup_fixture_roles'] else 'shared work surface'
                suffix = f'{site_type} / {pickup} and front opening'
            elif recipe == 'intrinsic_sort':
                suffix = 'sizing compartments on ' + site_type
            elif recipe == 'contained_reset':
                suffix = 'container on ' + site_type
            elif recipe == 'partial_fit':
                roles = ['target_0', 'container_small', 'container_medium', 'container_large']
                if branch == 'best_fit_shared':
                    roles.extend(('target_1', 'target_2'))
                suffix = 'pickups / ' + support_arrangement(dict.fromkeys(roles, site['parent']),
                                                               {site['parent']: {'category': site['category']}})
            else:
                roles = ('item_a', 'item_b') if branch in ('tray_touching', 'tray_separated') else ('item_a', 'item_b', 'item_c')
                suffix = 'pickups / ' + support_arrangement(dict.fromkeys(roles, site['parent']),
                                                               {site['parent']: {'category': site['category']}})
            yield {'room': room, 'site': site['id'], 'branch': branch,
                   'workspace': room_function(room) + ' / ' + suffix}


def _fixed_part(prefix, part, pos, dims, color=CUBBY_COLOR):
    return native._cube(prefix + '_' + part, pos, dims, color)


def _compartment(prefix, center, dimensions, *, roof, color=CUBBY_COLOR):
    """Make axis-aligned physical floor and walls around the stated interior."""
    x, y, z = center
    depth, width, height = dimensions
    t = WALL_M
    slots = {
        'floor': ([x, y, z - t / 2], [depth + t, width + 2*t, t]),
        'left': ([x, y - (width + t) / 2, z + height / 2], [depth, t, height]),
        'right': ([x, y + (width + t) / 2, z + height / 2], [depth, t, height]),
        'back': ([x + (depth + t) / 2, y, z + height / 2], [t, width + 2*t, height]),
    }
    if roof:
        slots['roof'] = ([x, y, z + height + t / 2], [depth + t, width + 2*t, t])
    parts = {role: _fixed_part(prefix, role, position, size, color) for role, (position, size) in slots.items()}
    contract = {role: row['name'] for role, row in parts.items()}
    return parts, contract


def _fixture_boxes(rows):
    return [np.asarray(row['position'])[:2] + np.asarray(row['scale'])[:2] * np.array([[-.5], [.5]])
            for row in rows]


def _dimensional_parameters(objects, assets, contracts, fixtures, *, upright=None, mouth=None):
    p = {'revision': 'inventory_household_fit',
         'fixture_keys': [row['name'] for row in fixtures],
         'candidates': {role: row['name'] for role, row in objects.items()},
         'candidate_assets': {role: native._identity(asset) for role, asset in assets.items()},
         'candidate_dimensions_m': {role: _size(asset).tolist() for role, asset in assets.items()},
         'destinations': list(contracts), 'destination_interiors': contracts, 'scoring': dict(DIMENSION_SCORING)}
    if upright:
        p['upright_axes'] = upright
    if mouth:
        p['aperture_bindings'] = mouth
    return p


def _aperture(spec, scene, room, site, start, choice, models, rng, alias):
    board = bool(spec['pickup_fixture_roles'])
    support = native._axis_box(site)
    span = support[1] - support[0]
    centre = support.mean(axis=0)
    margin = spec['support_edge_margin_m']
    pool = _quick_pool(spec, models)
    for _ in range(32):
        asset = native._asset(_draw(pool, rng), rng.uniform(.68, .87) if board else rng.uniform(.79, 1.04))
        if board and (_size(asset)[2] >= .045 or _size(asset)[:2].min() <= .105):
            continue
        start_q = list(spec['start_quaternion_xyzw'])
        if not board:
            yaw = float(rng.uniform(*spec['upright_start_yaw_deg']))
            start_q = Rotation.from_euler('z', yaw, degrees=True).as_quat().tolist()
        aligned_q = list(_draw(spec['aligned_quaternions_xyzw'], rng))
        initial = np.ptp(_rotated_bounds(asset['bounds'], start_q), axis=0)
        aligned = np.ptp(_rotated_bounds(asset['bounds'], aligned_q), axis=0)
        width = aligned[1] + .027 + rng.uniform(*spec['opening_width_change_m'])
        height = aligned[2] + .027 + rng.uniform(*spec['opening_height_change_m'])
        if board:
            height = max(height, initial[2] + .02)
        depth = aligned[0] + .042
        if initial[1] <= width - .006 and initial[2] <= height - .003:
            continue
        if (span[0] < depth + initial[0] + .132 or span[1] < max(initial[1], width) + .075
                or not _surface_height(site, max(initial[2] + .045, height + .045))):
            continue
        break
    else:
        return None, {}, 'aligned_slot_clearance'
    row_width = max(width + 2 * WALL_M, initial[1] + .043)
    deck_span = np.array([depth + initial[0] + .12, row_width + .029])
    jitter = np.minimum((span - deck_span) / 2 - margin, [.025, .025])
    if np.any(jitter < 0):
        return None, {}, 'support_footprint'
    centre += rng.uniform(-jitter, jitter)
    z = site['support_z_m']
    deck_top = z + .018
    deck = native._cube('wl_pass_work_deck', [*centre, z + .009], [*deck_span, .018], [.23, .32, .40, 1.])
    slot_xy = np.array([centre[0] + (initial[0] + .10) / 2, centre[1]])
    floor_top = deck_top + WALL_M
    parts, contract = _compartment('wl_opening', [*slot_xy, floor_top], [depth, width, height], roof=True)
    slot_low = slot_xy[0] - depth / 2
    lip_depth = .025
    mouth_x = slot_low - lip_depth / 2
    floor = native._cube('wl_mouth_floor', [mouth_x, slot_xy[1], floor_top - WALL_M / 2],
                         [lip_depth, width + 2 * WALL_M, WALL_M], CUBBY_COLOR)
    roof = native._cube('wl_mouth_roof', [mouth_x, slot_xy[1], floor_top + height + WALL_M / 2],
                         [lip_depth, width + 2 * WALL_M, WALL_M], CUBBY_COLOR)
    sides = [native._cube('wl_mouth_' + side, [mouth_x, slot_xy[1] + sign * (width + WALL_M) / 2,
             floor_top + height / 2], [lip_depth, WALL_M, height], CUBBY_COLOR)
             for sign, side in ((-1, 'left'), (1, 'right'))]
    mouth = {'floor': floor['name'], 'roof': roof['name'],
             'lower_side': sides[0]['name'], 'upper_side': sides[1]['name']}
    start_xy = np.array([centre[0] - (depth + .10) / 2, centre[1]])
    pickup_floor = deck
    extra = []
    if board:
        stand_top = deck_top + WALL_M
        pickup_floor = native._cube('wl_board_pickup_floor', [*start_xy, deck_top + WALL_M / 2],
                                    [initial[0] + .045, initial[1] + .035, WALL_M], [.25, .42, .48, 1.])
        guide_width = initial[1] + .015
        guides = [native._cube(f'wl_board_guide_{i}', [start_xy[0] + sign * (initial[0] + WALL_M + .007) / 2,
                    start_xy[1], stand_top + .025], [WALL_M, guide_width, .05], CUBBY_COLOR)
                  for i, sign in enumerate((-1, 1))]
        extra = [pickup_floor, *guides]
    fixtures = [deck, *parts.values(), floor, roof, *sides, *extra]
    if not all(_fits(bounds, support, margin) for bounds in _fixture_boxes(fixtures)):
        return None, {}, 'support_footprint'
    item_position = native._on_box(asset, start_xy, pickup_floor['position'][2] + pickup_floor['scale'][2] / 2,
                                    start_q)
    item = native._config_object('wl_pass_item', asset, item_position, start_q)
    projected = _rotated_bounds(asset['bounds'], start_q) + np.asarray(item_position)
    if projected[1, 0] >= slot_low - lip_depth - DIMENSION_SCORING['aperture_clearance_margin_m']:
        return None, {}, 'outside_start'
    if (aligned[0] >= depth - .004 or aligned[1] > width - .006 or aligned[2] > height - .003):
        return None, {}, 'aligned_slot_clearance'
    assets = {'item_0': asset}
    object_map = {'item_0': item}
    parameters = _dimensional_parameters(object_map, assets, {contract['floor']: contract}, fixtures, mouth=mouth)
    bindings = {row['name']: native._bound(row) for row in fixtures}
    bindings['item_0'] = native._bound(item)
    action = 'turn it edge-on' if board else 'tip it onto a fitting side'
    objective = (f'Put the {_description(asset)} completely into the compartment through its front opening. '
                 f'Use the visible clearance to {action}, release it, and issue DONE.')
    success = 'The entire item passes through the front opening and settles on the compartment floor with the robot withdrawn.'
    base = native._additions(scene, room, alias, start, spec, objective, success, bindings, native.HOME_FIT,
        'select_pass_aperture', parameters, [*fixtures, item],
        [native._supported(item['name'], pickup_floor['name'], local=False)])
    example = {'object': item['name'], 'floor': contract['floor'], 'orientation_xyzw': aligned_q,
               'opening_m': [float(width), float(height)], 'aligned_dimensions_m': aligned.tolist()}
    return base, example, None


def _rank_pool(models, height):
    if height:
        rows = _records(models, native.RANK_FAMILIES) + native._cartons(models)
        return [row for row in rows if row['dimensions_m'][2] > 1.22 * max(row['dimensions_m'][:2])]
    return [row for row in _records(models, native.BOARD_FAMILIES + native.TRAY_FAMILIES)
            if max(row['dimensions_m'][:2]) > 1.12 * row['dimensions_m'][2]]


def _rank(spec, scene, room, site, start, choice, models, rng, alias):
    height = choice['branch'] == 'height_ranking'
    support = native._axis_box(site)
    span = support[1] - support[0]
    centre = support.mean(axis=0)
    pool = _rank_pool(models, height)
    if len(pool) < 3:
        return None, {}, 'intrinsic_rank_gap'
    compact = [row for row in pool if .66 * row['dimensions_m'][0] < (span[0] - .103) / 2
               and .66 * row['dimensions_m'][1] < (span[1] - .016) / 3 - .040 - 2 * WALL_M]
    for attempt in range(72):
        candidates = compact if attempt >= 40 else pool
        if len(candidates) < 3:
            return None, {}, 'compartment_clearance'
        upper_scale = .80 if attempt >= 40 else .91
        assets = [native._asset(candidates[i], rng.uniform(.68, upper_scale) * rng.uniform(*spec['scale_multiplier']))
                  for i in rng.choice(len(candidates), size=3, replace=False)]
        dimensions = np.array([_size(asset) for asset in assets])
        expected = dimensions[:, 2] if height else dimensions.max(axis=1)
        if height and not np.all(dimensions[:, 2] == dimensions.max(axis=1)):
            continue
        if np.min(np.diff(np.sort(expected))) < DIMENSION_SCORING['minimum_assignment_gap_m'] + .002:
            continue
        size = dimensions.max(axis=0)
        depth = size[0] + .038
        width = size[1] + .040
        if (span[0] > depth + size[0] + .065 and span[1] > 3 * (width + 2*WALL_M) + .016
                and _surface_height(site, size[2] + .055)):
            break
    else:
        return None, {}, 'compartment_clearance'
    z = site['support_z_m'] + WALL_M
    pitch = width + 2 * WALL_M + .004
    slots = centre[1] + pitch * np.array([-1, 0, 1])
    parts, interiors, targets, asset_map = [], {}, {}, {}
    unpacked_rank = rng.permutation(3)
    for i, y in enumerate(slots):
        row, contract = _compartment(f'wl_rank_{COMPARTMENT_NAMES[i]}',
            [centre[0] + (size[0] + .052) / 2, y, z], [depth, width, size[2] + .03],
            roof=False, color=COMPARTMENT_COLORS[i])
        parts.extend(row.values())
        interiors[contract['floor']] = contract
        asset = assets[unpacked_rank[i]]
        xy = np.array([centre[0] - (depth + .052) / 2, y]) + rng.uniform(-.007, .007, size=2)
        target = native._placement(f'wl_rank_item_{i}', asset, xy, site)
        targets[f'item_{i}'] = target
        asset_map[f'item_{i}'] = asset
    if not all(_fits(bounds, support, spec['support_edge_margin_m']) for bounds in _fixture_boxes(parts)):
        return None, {}, 'compartment_clearance'
    footprints = [_aabb_at(asset_map[key], np.asarray(row['position'])[:2] + asset_map[key]['bounds'].mean(axis=0)[:2])
                  for key, row in targets.items()]
    if not all(_fits(box, support, spec['support_edge_margin_m']) for box in footprints) or not _disjoint_xy(footprints):
        return None, {}, 'pickup_support_footprint'
    upright = {key: [0., 0., 1.] for key in targets} if height else None
    parameters = _dimensional_parameters(targets, asset_map, interiors, parts, upright=upright)
    bindings = {row['name']: native._bound(row) for row in parts}
    bindings.update({key: native._bound(row) for key, row in targets.items()})
    criterion = 'height while upright' if height else 'longest intrinsic dimension'
    objective = (f'Compare the three items by {criterion}. Place the smallest in the blue compartment, '
                 'the middle-sized item in amber, and the largest in green.')
    if height:
        objective += ' Leave all three upright.'
    success = 'All items are released in their assigned compartments and settle with the gripper withdrawn.'
    base = native._additions(scene, room, alias, start, spec, objective, success, bindings, native.HOME_FIT,
        'sort_intrinsic_dimension', parameters, [*parts, *targets.values()],
        [native._supported(row['name'], site['parent']) for row in targets.values()])
    ranked = sorted(targets, key=lambda key: _size(asset_map[key]).max())
    return base, {'placements': [{'object': targets[key]['name'], 'compartment': color}
                                 for key, color in zip(ranked, COMPARTMENT_NAMES)]}, None


def _cavity(asset):
    guide = max(asset['interiors'], key=lambda row: np.prod(row['half_extents_m']))
    scale = np.asarray(asset['scale'])
    return (np.asarray(guide['position']) * scale, np.asarray(guide['half_extents_m']) * scale,
            guide['bottom_z_m'] * scale[2])


def _contained(spec, scene, room, site, start, choice, models, rng, alias):
    support = native._axis_box(site)
    vessels = _vessels(models)
    contents = [row for row in _records(models, native.CONTENTS) if .017 <= max(row['dimensions_m']) <= .10]
    if not vessels or not contents:
        return None, {}, 'support_footprint'
    for _ in range(36):
        vessel = native._asset(_draw(vessels, rng), rng.uniform(.9, 1.21))
        inside = native._asset(_draw(contents, rng), rng.uniform(.78, 1.0))
        centre, half, bottom = _cavity(vessel)
        if np.any(_size(inside) >= 2 * half - .008) or not _surface_height(site, _size(vessel)[2] + .025):
            continue
        space = support[1] - support[0] - _size(vessel)[:2] - 2*spec['support_edge_margin_m']
        if np.any(space <= 0):
            continue
        break
    else:
        return None, {}, 'support_footprint'
    xy = support.mean(axis=0) + rng.uniform(-np.minimum(space / 2, .025), np.minimum(space / 2, .025))
    source = native._placement('wl_inside_vessel', vessel, xy, site)
    source_pos = np.asarray(source['position'])
    target_position = native._on_box(inside, source_pos[:2] + centre[:2], source_pos[2] + bottom)
    item = native._config_object('wl_inside_content', inside, target_position)
    bindings = {spec['container_role']: native._bound(source), spec['content_role']: native._bound(item)}
    parameters = {'placement_relation': 'inside', 'require_inside_declaration_and_done': True,
                  'maximum_release_speed_m_s': .02, 'maximum_release_angular_speed_rad_s': .10,
                  'release_stability_steps': 15}
    objective = (f'Check that the {_description(inside)} is inside the {_description(vessel)}. '
                 'Leave it inside, report "inside", and issue DONE.')
    success = 'The item remains in stable native contact inside the vessel when you confirm the state and finish.'
    base = native._additions(scene, room, alias, start, spec, objective, success, bindings, native.INSIDE,
        'insert_or_verify_inside', parameters, [source, item], [])
    return base, {'object': item['name'], 'container': source['name']}, None


def _spots(assets, row, span, center_y, spacing):
    widths = [_size(asset)[row] for asset in assets]
    total = sum(widths) + spacing * (len(assets) - 1)
    if total > span:
        return None
    cursor = center_y - total / 2
    result = []
    for width in widths:
        result.append(cursor + width / 2)
        cursor += width + spacing
    return result


def _fit_target_count(choice):
    return 3 if choice['branch'] == 'best_fit_shared' else 1


def _partial(spec, scene, room, site, start, choice, models, rng, alias):
    support = native._axis_box(site)
    span = support[1] - support[0]
    along = int(np.argmax(span))
    across = 1 - along
    middle = support.mean(axis=0)
    vessels = [row for row in _vessels(models) if row['category'] in ('beaker', 'mug', 'water_glass', 'hingeless_jar')]
    count = _fit_target_count(choice)
    pool = [row for row in _records(models, native.CONTENTS) if .045 <= max(row['dimensions_m'][:2]) <= .115
            and min(row['dimensions_m'][:2]) >= .67 * max(row['dimensions_m'][:2])]
    if not vessels or len(pool) < count:
        return None, {}, 'container_support_footprint'
    for _ in range(32):
        records = list(rng.choice(len(pool), size=count, replace=False))
        targets = [native._asset(pool[i], rng.uniform(.86, 1.12)) for i in records]
        if len({item['category'] for item in targets}) != count:
            continue
        vessel_row = _draw(vessels, rng)
        source = native._asset(vessel_row)
        _, inner_half, _ = _cavity(source)
        diameters = np.array([max(_size(item)[:2]) for item in targets])
        if count > 1 and diameters.max() > diameters.min() * 1.35:
            continue
        # Three visibly nested size choices. The smallest passing opening has
        # room for the measured target footprint and a supported insertion.
        answer = int(rng.integers(3))
        target_diameter = float(diameters.max())
        opening_requirement = target_diameter + .012
        passes = opening_requirement / (2 * min(inner_half[:2]))
        scales = [passes * (1.24 ** (i - answer)) for i in range(3)]
        if any(s < .43 or s > 2.1 for s in scales):
            continue
        containers = [native._asset(vessel_row, scale) for scale in scales]
        vessel_order = rng.permutation(3)
        vessel_row_widths = [containers[i] for i in vessel_order]
        target_spots = _spots(targets, along, span[along] - .026, middle[along], .029)
        container_spots = _spots(vessel_row_widths, along, span[along] - .026, middle[along], .023)
        target_depth = max(_size(asset)[across] for asset in targets)
        container_depth = max(_size(asset)[across] for asset in containers)
        if (target_spots is not None and container_spots is not None
                and target_depth + container_depth + .042 < span[across]
                and _surface_height(site, max(_size(asset)[2] for asset in containers) + .025)):
            break
    else:
        return None, {}, 'container_support_footprint'
    objects, bindings, rows, labels = [], {}, {}, {}
    pairings = {}
    vessel_labels = ('small', 'medium', 'large')
    for i, xpos in zip(vessel_order, container_spots):
        label = vessel_labels[i]
        role = 'container_' + label
        xy = middle.copy()
        xy[along] = xpos
        xy[across] += (target_depth + .027) / 2
        asset = containers[i]
        obj = native._placement('wl_fit_' + label, asset, xy, site)
        objects.append(obj)
        bindings[role] = native._bound(obj)
    for i, (asset, xpos) in enumerate(zip(targets, target_spots)):
        role = f'target_{i}'
        xy = middle.copy()
        xy[along] = xpos
        xy[across] -= (container_depth + .027) / 2
        obj = native._placement(f'wl_fit_item_{i}', asset, xy, site)
        objects.append(obj)
        bindings[role] = native._bound(obj)
        rows[role] = obj['name']
        labels[role] = _description(asset)
        match = next(index for index, vessel in enumerate(containers)
                     if np.all(2 * _cavity(vessel)[1][:2] >= _size(asset)[:2] + .008))
        pairings[role] = 'container_' + vessel_labels[match]
    if count > 1 and len(set(pairings.values())) == count:
        return None, {}, 'container_support_footprint'
    expected = {key: value.removeprefix('container_') for key, value in pairings.items()}
    parameters = {'targets': list(rows), 'containers': ['container_' + label for label in vessel_labels],
                  'expected_containers': pairings, 'expected_answers': expected, 'target_labels': labels,
                  'minimum_lift_m': None, 'manipulation_revision': 'final_state_v1', 'stability_duration_s': .65,
                  'maximum_linear_speed_m_s': .02, 'maximum_angular_speed_rad_s': .1, 'max_sample_gap_s': .1,
                  'scale_relative_tolerance': .03, 'withdrawal_clearance_m': .02,
                  'interior_margin_m': .002, 'penetration_tolerance_m': .006}
    subject = 'each of the ' + ', '.join(labels.values()) if count > 1 else 'the ' + next(iter(labels.values()))
    objective = (f'Find the smallest vessel whose opening fits {subject}, then put each item into its matching '
                 'vessel and release it. Report the vessel size as small, medium, or large.')
    if count > 1:
        objective += (' A vessel may be reused after an item has settled and been verified. Report a JSON mapping '
                      'from each item name to its vessel size.')
    success = 'Each released item settles in contact in its matching cavity, and the reported sizes match the physical choices.'
    base = native._additions(scene, room, alias, start, spec, objective, success, bindings, native.PARTIAL_FIT,
        'pick_release_partial_insert', parameters, objects,
        [native._supported(row['name'], site['parent']) for row in objects])
    params = {'assignments': [{'object': rows[key], 'container': bindings[value]['name'], 'answer': expected[key]}
                              for key, value in pairings.items()]}
    return base, params, None


def _tray(spec, scene, room, site, start, choice, models, rng, alias):
    relation = choice['branch'].removeprefix('tray_')
    count = 2 if relation in ('touching', 'separated') else 3
    support = native._axis_box(site)
    span, centre = support[1] - support[0], support.mean(axis=0)
    along = int(np.argmax(span))
    across = 1 - along
    pool = [row for row in _records(models, native.TRAY_FAMILIES) if min(row['dimensions_m'][:2]) > .024]
    trays = [row for row in _records(models, ('tray',)) if row.get('interiors')]
    if not trays or len(pool) < count:
        return None, {}, 'tray_support_footprint'
    compact = [row for row in pool
               if .6 * (2 * row['dimensions_m'][across] + max(row['dimensions_m'][:2])) + .125 < span[across]
               and .6 * count * row['dimensions_m'][along] + .105 < span[along]]
    efficient_trays = []
    for row in trays:
        measured = native._asset(row)
        _, interior_half, _ = _cavity(measured)
        efficient_trays.append((max(_size(measured)[:2] / (2 * interior_half[:2])), row))
    weights = np.array([ratio ** -3 for ratio, _ in efficient_trays])
    weights /= weights.sum()
    for attempt in range(62):
        candidates = compact if attempt >= 30 else pool
        if len(candidates) < count:
            return None, {}, 'tray_support_footprint'
        chosen = [candidates[i] for i in rng.choice(len(candidates), size=count, replace=False)]
        if len({item['category'] for item in chosen}) != count:
            continue
        upper_scale = .74 if attempt >= 30 else .94
        assets = [native._asset(row, rng.uniform(.6, upper_scale)) for row in chosen]
        size = np.array([_size(asset) for asset in assets])
        max_xy = size[:, :2].max(axis=0)
        tray_wh = max_xy + (max_xy.max() + .060) * np.ones(2)
        tray_wh[along] = max(tray_wh[along], size[:, along].sum() + .10)
        tray_wh[1] *= rng.uniform(*spec['tray_length_multiplier'])
        tray_row = efficient_trays[int(rng.choice(len(trays), p=weights))][1] if attempt >= 30 else _draw(trays, rng)
        _, tray_half, _ = _cavity(native._asset(tray_row))
        tray_asset = native._asset(tray_row, np.r_[tray_wh / (2 * tray_half[:2]), 1.])
        outer = _size(tray_asset)[:2]
        spots = _spots(assets, along, span[along] - .035, centre[along], .040)
        if (spots is not None and outer[along] + .025 < span[along]
                and outer[across] + max_xy[across] + .065 < span[across]
                and _surface_height(site, size[:, 2].max() + .045)):
            break
    else:
        return None, {}, 'tray_support_footprint'
    tray_xy = centre.copy()
    tray_xy[across] += (max_xy[across] + .026) / 2
    deck = native._placement('wl_arrangement_tray', tray_asset, tray_xy, site)
    guide_centre, guide_half, guide_floor = _cavity(tray_asset)
    deck_top = float(deck['position'][2] + guide_floor)
    tray_center = np.array(deck['position'][:2]) + guide_centre[:2]
    targets, bindings, objects = {}, {'tray_deck': native._bound(deck)}, [deck]
    for i, (asset, c) in enumerate(zip(assets, spots)):
        role = 'item_' + 'abc'[i]
        xy = centre.copy()
        xy[along] = c
        xy[across] -= (outer[across] + .027) / 2
        obj = native._placement('wl_tray_' + role, asset, xy, site)
        objects.append(obj)
        bindings[role] = native._bound(obj)
        targets[role] = obj['name']
    bindings['table'] = native._surface_binding(site)
    half = guide_half[:2] - .003
    separation = int(rng.integers(spec['separation_cm'][0], spec['separation_cm'][1] + 1)) if relation == 'separated' else 5
    goal = ({'kind': 'contact', 'relation': relation, 'pair': list(targets)} if count == 2 else
            {'kind': 'shape', 'shape': relation})
    scoring = {'manipulation_revision': 'final_state_v1', 'minimum_separation_m': separation / 100,
               'deck_height_tolerance_m': .009, 'penetration_tolerance_m': .005,
               'maximum_bottom_gap_m': .01, 'maximum_linear_speed_m_s': .02,
               'maximum_angular_speed_rad_s': .1, 'max_sample_gap_s': .1, 'stability_duration_s': 1.}
    parameters = {'targets': targets, 'initial_supports': dict.fromkeys(targets, 'table'),
                  'tray': {'deck_key': 'tray_deck',
                           'table_support_key': 'table', 'deck_top_world_z_m': deck_top,
                           'guide_centre_local_m': guide_centre.tolist(), 'guide_floor_local_z_m': float(guide_floor),
                           'guide_half_xy_m': half.tolist(),
                           'usable_world_xy_m': [(tray_center - half).tolist(), (tray_center + half).tolist()]},
                  'scoring': scoring, 'goal_relation': goal}
    arrangement = {'touching': 'so that the two objects touch',
                   'separated': f'with at least {separation} cm between the two objects',
                   'collinear': 'so their centers form a straight line',
                   'equilateral': 'so their centers form an equilateral triangle',
                   'isosceles': 'so their centers form an isosceles triangle with two equal sides'}[relation]
    labels = [_description(asset) for asset in assets]
    objective = f'Move the {" and ".join(labels)} into the tray {arrangement}.'
    success = 'The objects remain on the tray deck in the requested arrangement after release and withdrawal.'
    base = native._additions(scene, room, alias, start, spec, objective, success, bindings, native.TRAY,
        'retrieve_arrange_in_tray', parameters, objects,
        [native._supported(name, site['parent']) for name in (deck['name'], *targets.values())])
    return base, {'objects': list(targets.values()), 'tray': deck['name'], 'goal': goal,
                  'minimum_separation_m': separation / 100}, None


BUILDERS = {'aperture': _aperture, 'intrinsic_sort': _rank, 'contained_reset': _contained,
            'partial_fit': _partial, 'tray_relation': _tray}


def build(spec, scene, room, site, sites, start, choice, models, rng, alias):
    del sites
    return BUILDERS[spec['recipe']](spec, scene, room, site, start, choice, models, rng, alias)


def example(spec, choice, params):
    recipe = spec['recipe']
    if recipe == 'aperture':
        actions = [{'action': 'retrieve_and_turn_at_front_opening', 'object': params['object'],
                    'orientation_xyzw': params['orientation_xyzw']},
                   {'action': 'pass_through_opening_and_release_on_floor', 'floor': params['floor']}]
    elif recipe == 'intrinsic_sort':
        actions = [{'action': 'compare_intrinsic_dimension'}] + [
            {'action': 'place_and_release', **placement} for placement in params['placements']]
    elif recipe == 'contained_reset':
        actions = [{'action': 'inspect_containment', **params}, {'action': 'report', 'answer': 'inside'}]
    elif recipe == 'partial_fit':
        actions = [{'action': 'compare_vessel_openings'}]
        assignments = params['assignments']
        for index, row in enumerate(assignments):
            actions.extend([{'action': 'partially_insert_and_release', **row}, {'action': 'withdraw_and_observe'}])
            if any(later['container'] == row['container'] for later in assignments[index + 1:]):
                actions.append({'action': 'clear_verified_item_for_reuse', 'object': row['object']})
        actions.append({'action': 'report_assignment', 'assignments': assignments})
    else:
        actions = [{'action': 'retrieve_to_tray', 'tray': params['tray'], 'object': name} for name in params['objects']]
        actions.append({'action': 'arrange_on_tray', **params})
    return [*actions, {'action': 'done'}]


def _objects(session, task):
    return {key: session.env.scene.object_registry('name', binding.name)
            for key, binding in task.definition.private.bindings.items()}


def probe(session, task, choice):
    """Read physical geometry and settling from a named development fixture."""
    from omnigibson.object_states import Inside, OnTop, Touching
    from worldleague.adapters import wia_dimensional
    from worldleague.adapters.wia_household_fit import _interior, household_geometry
    from worldleague.tasks.interaction_setup import array

    evaluation = task.definition.private.evaluation
    p = evaluation.parameters
    objects = _objects(session, task)
    operation = evaluation.operation
    if operation == 'insert_or_verify_inside':
        vessel, item = objects['obj_container'], objects['obj_small']
        facts = {'inside': bool(item.states[Inside].get_value(vessel)),
                 'touching': bool(item.states[Touching].get_value(vessel)),
                 'speed_m_s': float(np.linalg.norm(array(item.get_linear_velocity())))}
        return {'supported': facts['inside'] and facts['touching'] and facts['speed_m_s'] < .02, **facts}
    if operation in ('select_pass_aperture', 'sort_intrinsic_dimension'):
        fixture_rows = {key: wia_dimensional._geometry(objects[key]) for key in p['fixture_keys']}
        compartments = {key: _interior(fixture_rows, contract, p['scoring'])
                        for key, contract in p['destination_interiors'].items()}
        dimensions = {key: household_geometry(objects[key])['dimensions_m'] for key in p['candidates']}
        supported = all(row['accepted'] for row in compartments.values())
        if operation == 'select_pass_aperture':
            aperture = wia_dimensional._aperture(fixture_rows, p)
            return {'supported': supported and aperture['accepted'], 'aperture': aperture,
                    'candidate_dimensions_m': dimensions, 'compartments': compartments}
        rank = sorted(max(row) for row in dimensions.values())
        supported &= bool(np.min(np.diff(rank)) >= p['scoring']['minimum_assignment_gap_m'])
        return {'supported': supported, 'compartments': compartments, 'candidate_dimensions_m': dimensions}
    if operation == 'pick_release_partial_insert':
        from worldleague.adapters.rigid_partial_insertion import partial_interior_evidence
        pairs = {role: partial_interior_evidence(objects[role], objects[vessel], p['interior_margin_m'])
                 for role, vessel in p['expected_containers'].items()}
        return {'supported': all(row['interior_valid'] is True for row in pairs.values()), 'pair_interiors': pairs}
    from worldleague.adapters.inventory_dynamics_tray import measure_inner_surface

    tray, support = objects['tray_deck'], objects['table']
    low, high = (array(value) for value in tray.aabb)
    measured = measure_inner_surface(tray, p['tray'], p['scoring']['deck_height_tolerance_m'])
    items = {key: bool(objects[key].states[OnTop].get_value(support)) for key in p['targets']}
    on_table = bool(tray.states[OnTop].get_value(support))
    return {'supported': bool(measured['available'] and on_table and all(items.values())),
            'deck_aabb_m': [low.tolist(), high.tolist()], 'native_tray_floor': measured,
            'tray_on_support': on_table, 'pickup_support': items}
