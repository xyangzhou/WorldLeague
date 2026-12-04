"""Load cover tasks using the native cloth redrape and reveal evaluators.

Run through ``worldleague scene`` with a uncover_object definition.
"""

from . import active_layout, deformable_redrape, physical_structure_deformable


def configure_scene(config, parameters):
    from omnigibson.macros import gm

    # Native cloth needs the same physics configuration as BEHAVIOR's deformable tasks.
    with gm.unlocked():
        gm.USE_GPU_DYNAMICS = True
        gm.ENABLE_FLATCACHE = False
    active_layout.configure_scene(config, parameters)
    return deformable_redrape.configure_scene(config, parameters)


def postprocess_joint_world(session, parameters):
    return active_layout.postprocess_joint_world(session, parameters)


def initialize_scene(session, parameters):
    receipt = deformable_redrape.initialize_scene(session, parameters)
    deformable_redrape.on_interaction_initialized(session, receipt)
    return receipt


def create_evaluator(session, controller, config, output):
    if config['operation'] == physical_structure_deformable.OPERATION:
        return physical_structure_deformable.create_evaluator(session, controller, config, output)
    return deformable_redrape.create_evaluator(session, controller, config, output)
