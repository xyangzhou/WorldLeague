"""Author the scene-first navigation and grounding templates.

Run via ``worldleague template-prepare`` or a named development fixture.
"""

from importlib import import_module

from . import navigation_collection as collection


BRANCHES = {
    'd1-ordered-room-pickup': ('ordered_pickup',),
    'd2-collect-by-category': ('category_collection',),
    'd2-locate-by-landmarks': ('nearest_anchor', 'shared_anchor_room', 'anchor_room'),
    'd2-uncover-hidden-objects': ('uncover_one', 'uncover_select'),
    'd2-interpret-mirror-cues': ('mirror_reflected/deliver indicated real item',
                                   'mirror_reflected/selected_farther', 'mirror_reflected/selected_nearer',
                                   'mirror_reflected/reverse_initial_distance_order',
                                   'mirror_reflected/deliver according to appearance mode',
                                   'mirror_direct/deliver according to appearance mode'),
    'd2-inspect-then-deliver': ('mark_accept', 'mark_replace', 'resident_delivery', 'drawer_mark_match'),
}

_FAMILIES = {'d2-locate-by-landmarks': 'anchors', 'd2-uncover-hidden-objects': 'uncover',
             'd2-interpret-mirror-cues': 'mirror', 'd2-inspect-then-deliver': 'inspection'}


def _family(template):
    if template in ('d1-ordered-room-pickup', 'd2-collect-by-category'):
        return collection
    return import_module('.navigation_' + _FAMILIES[template], __package__)


ordered_choices = collection.ordered_choices


def choices(spec, scene, rooms, models):
    template = spec['id']
    if template == 'd1-ordered-room-pickup':
        yield from ordered_choices(spec, scene, rooms, models)
    elif template == 'd2-collect-by-category':
        yield from collection.search_choices(spec, scene, rooms, models)
    else:
        yield from _family(template).choices(spec, scene, rooms, models)


def build(spec, scene, rooms, choice, models, rng, alias):
    return _family(spec['id']).build(spec, scene, rooms, choice, models, rng, alias)


def example(spec, choice, outcome):
    return _family(spec['id']).example(spec, outcome)


def probe(session, task, choice):
    branch = choice['branch']
    template = next(template for template, branches in BRANCHES.items() if branch in branches)
    return _family(template).probe(session, task, choice)
