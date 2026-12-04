"""Set up marked drawer and resident inspection tasks with native hardware.

Run through ``worldleague scene`` with an inspect_then_deliver definition.
"""

from . import active_layout, inventory_candidates as candidates
from worldleague.candidates import drawer_match


def configure_scene(config, parameters):
    if parameters['prototype'] == drawer_match.PROTOTYPE:
        return active_layout.configure_scene(config, {'layout': parameters['layout'], 'revision': drawer_match.BRANCH})
    return candidates.configure_scene(config, parameters)


def postprocess_joint_world(session, parameters):
    return candidates.postprocess_joint_world(session, parameters)


def initialize_scene(session, parameters):
    if parameters['prototype'] == drawer_match.PROTOTYPE:
        return drawer_match.initialize_scene(session, parameters)
    if parameters['prototype'] != 'M3':
        return candidates.initialize_scene(session, parameters)

    from omnigibson.object_states import Open

    units = [session.env.scene.object_registry('name', name) for name in parameters['contract']['content_by_unit']]
    for unit in units:
        unit.states[Open].set_value(True)
    receipt = candidates.initialize_scene(session, parameters)
    for unit in units:
        unit.states[Open].set_value(False)
    for _ in range(20):
        session.pipeline.og.sim.step()
    return receipt


create_evaluator = candidates.create_evaluator
