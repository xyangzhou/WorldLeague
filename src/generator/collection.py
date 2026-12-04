"""Bind collection objects and choose reachable rooms. Use worldleague template-fixture --help."""

from copy import deepcopy


COLLECTION_MODULE = "worldleague.adapters.wia_room_collection"


def collection_parameters(spec, scene):
    """Return the constructor and initializer parameters for room collection."""
    patches = scene['scene']['variants'][spec['variant']]['patches']
    return [patch['parameters'] for patch in patches if patch.get('module') == COLLECTION_MODULE]


def reachable_rooms(adjacency, start):
    visited, pending = {start}, [start]
    while pending:
        neighbors = set(adjacency.get(pending.pop(), [])) - visited
        pending.extend(neighbors)
        visited.update(neighbors)
    return visited


def choose(rng, choices):
    return choices[int(rng.integers(len(choices)))]


def replace_objective(task, objective):
    _, delimiter, suffix = task['public']['objective'].partition('\n\nFINAL QA AFTER INTERACTION')
    task['public']['objective'] = objective + delimiter + suffix


def collection_objective(route, objects):
    rooms = ', then '.join(room.replace('_', ' ') for room in route)
    pickups = [f"the {row['public_name']} in {row['room'].replace('_', ' ')}" for row in objects]
    return (f'Visit {rooms}, in that order. Pick up {", ".join(pickups[:-1])} and '
            f'{pickups[-1]} in the same order. Place every selected object on the tray held in your right hand.')


def bind_collection(spec, task, scene, objects, route, start):
    """Use one inventory for construction, physical scoring, and terminal QA."""
    private = task['private']
    evaluation = private['evaluation']
    parameters = evaluation['parameters']
    previous = set(parameters['targets']) | {row['name'] for row in parameters['layout']['added_inventory']
                                             if row['role'] == 'target'}
    names = [row['name'] for row in objects]
    for values in [parameters, *collection_parameters(spec, scene)]:
        layout = values['layout']
        layout['added_inventory'] = deepcopy(objects) + [
            row for row in layout['added_inventory'] if row['name'] not in previous]
        layout['route'] = list(route)
        layout['robot_start'].update(position=start['position'], orientation=start['orientation'])
        values['targets'] = list(names)
    private['bindings'] = {row['name']: {key: row[key] for key in ('name', 'category', 'model')}
                           for row in objects} | {
        key: value for key, value in private['bindings'].items() if key not in previous}
    evaluation['binding_keys'] = names + [key for key in evaluation['binding_keys'] if key not in previous]
