"""Select and name native room anchors. Use through template preparation."""

from collections import Counter
from itertools import combinations

from .benchmark_choices import room_function, surface
from .collection import choose, reachable_rooms
from .scene_workspace import make_base, start_pose


MODULE = 'worldleague.adapters.inventory_navigation_anchors'
RELATIONS = {'anchor_room': 'object_in_region', 'nearest_anchor': 'object_closer_region',
             'shared_anchor_room': 'objects_same_region'}
STRUCTURE = {'floors', 'floor', 'walls', 'wall', 'ceilings', 'ceiling', 'door', 'roof', 'background',
             'railing', 'window', 'fixed_window', 'openable_window'}


def _objects(rooms):
    native = {}
    for room, record in rooms.items():
        for row in record.get('native_objects', ()):
            if row['name'] not in native or row.get('runtime_room') == room == row.get('map_room'):
                native[row['name']] = (room, row)
    return native


def _workspace(rows):
    return 'anchors ' + ' | '.join(f'{room_function(room)}/{surface(row["category"])}' for room, row in rows)


def choices(spec, scene, rooms, models):
    objects = _objects(rooms)
    counts = Counter(row['category'] for _, row in objects.values())
    anchors = [value for value in objects.values()
               if value[1]['fixed_base'] and counts[value[1]['category']] == 1
               and value[1]['category'] not in STRUCTURE
               and value[1].get('runtime_room') == value[0] == value[1].get('map_room')]
    adjacency = {name: row['connected_rooms'] for name, row in rooms.items()}
    starts = {room for room, record in rooms.items() if any(site['kind'] == 'standing' for site in record['sites'])}
    for index, anchor in enumerate(anchors):
        room, obj = anchor
        connected = reachable_rooms(adjacency, room)
        if not connected.intersection(starts):
            continue
        if len(connected) > 1:
            for branch in ('anchor_room', 'nearest_anchor'):
                yield {'branch': branch, 'room': room, 'workspace': _workspace([anchor]),
                       'anchors': [obj['name']], 'calibration': branch}
        for second_room, second in anchors[index + 1:]:
            if second_room not in connected:
                continue
            yield {'branch': 'shared_anchor_room', 'room': room,
                   'workspace': _workspace([anchor, (second_room, second)]),
                   'anchors': [obj['name'], second['name']], 'calibration': 'shared_anchor_room'}


def build(spec, scene, rooms, choice, models, rng, alias):
    native = _objects(rooms)
    rows = [native[name] for name in choice['anchors']]
    regions = [room for room, _ in rows]
    connected = sorted(reachable_rooms({name: row['connected_rooms'] for name, row in rooms.items()}, regions[0]))
    starts = [site for room in connected for site in rooms[room]['sites'] if site['kind'] == 'standing']
    standing = choose(rng, starts)
    start = start_pose(standing)
    names = [row['category'].replace('_', ' ') for _, row in rows]
    bindings = {f'anchor_{i}': {key: row[key] for key in ('name', 'category', 'model')}
                for i, (_, row) in enumerate(rows, 1)}
    relation = RELATIONS[choice['branch']]
    if relation == 'objects_same_region':
        question = f'Are the {names[0]} and the {names[1]} in the same room?'
        answer = 'Yes' if regions[0] == regions[1] else 'No'
        options, candidates = ['Yes', 'No'], []
    else:
        sizes = [n for n in spec['option_counts'] if n <= len(connected)]
        count = choose(rng, sizes)
        choices = list(combinations((room for room in connected if room != regions[0]), count - 1))
        candidates = [regions[0], *choose(rng, choices)]
        rng.shuffle(candidates)
        options = [room.replace('_', ' ') for room in candidates]
        answer = regions[0].replace('_', ' ')
        verb = f'contains the {names[0]}' if relation == 'object_in_region' else f'is closest to the {names[0]}'
        question = f'Which room {verb}? Choose from {", ".join(options)}.'
    p = {'revision': 'inventory_room_anchors', 'actual_capability': 'observed_anchor_region_relation',
         'legacy_operation': 'anchor_region_exploration', 'arrival_report_required': True,
         'source_task_type': relation, 'target_regions': regions, 'required_regions': list(dict.fromkeys(regions)),
         'candidate_regions': candidates, 'anchor_preservation_tolerance_m': .02,
         'required_anchor_bindings': list(bindings), 'public_anchor_labels': dict(zip(bindings, names)),
         'source_qa': {'question': question, 'answer': answer, 'options': options, 'scored': True},
         'layout': {'scene_model': scene, 'rooms': connected, 'robot_start': start, 'objects': []}}
    objective = f'{question} Inspect each named object and report it from the view where you saw it before answering.'
    base = make_base(spec, scene, standing['room'], alias, start, objective=objective,
                     success='Report the observed anchors and answer the room relation correctly.',
                     bindings=bindings, module=MODULE, operation='answer_observed_anchor_region_relation',
                     parameters=p, source_room='full_scene', defaults={'max_steps': 160})
    return base, {'anchors': names, 'answer': answer}, None


def probe(session, task, choice):
    from worldleague.adapters.inventory_navigation_anchors import native_relation

    objects = [session.env.scene.object_registry('name', name) for name in choice['anchors']]
    if any(obj is None for obj in objects):
        return {'supported': False, 'reason': 'native_anchor_unavailable'}
    relation = native_relation(session.env.scene, objects, task.definition.private.evaluation.parameters)
    return {'supported': bool(relation['region_relation_consistent']), **relation}


def example(spec, outcome):
    return [{'action': 'observe_anchor', 'object': name} for name in outcome['anchors']] + [
        {'action': 'answer_region_relation', 'answer': outcome['answer']}]
