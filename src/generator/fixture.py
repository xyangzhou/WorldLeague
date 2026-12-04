"""Run a named development fixture on a GPU. Use worldleague template-fixture --help."""

import json
from pathlib import Path
import random

import numpy as np

from .templates import declarations, template_id


def load_reference(alias, destination):
    """Load an explicitly authored development source by name."""
    from worldleague.tasks.loader import load_task

    root = destination / alias / "definition"
    if (root / "catalogue.json").is_file():
        meta = json.loads((root / "catalogue.json").read_text())
        if template_id(meta.get("generator_template")) in declarations():
            return load_task(alias, benchmark=root)
    if alias in {source for spec in declarations().values() for source in spec["sources"]}:
        return load_task(alias)
    raise ValueError("Select a named template development definition.")


def open_fixture(alias, gpu, destination):
    from worldleague.cli import device
    from worldleague.resources import CONFIG_ROOT, ESI_ROOT
    from worldleague.runtime.device import install_gpu_selection, isolate_texture_cache
    from worldleague.tasks.scene import DeclarativeScene

    task = load_reference(alias, destination)
    out = destination / alias
    out.mkdir(parents=True, exist_ok=True)
    install_gpu_selection(json.loads(Path(device(gpu, out)).read_text()))
    import os
    import torch
    from omnigibson import simulator
    from worldharness.r1 import ESISession, GripperControlConfig, ObservationConfig, PerformanceCounters

    isolate_texture_cache(simulator, os.environ["OMNIGIBSON_APPDATA_PATH"])
    random.seed(task.seed)
    np.random.seed(task.seed)
    torch.manual_seed(task.seed)
    adapter = DeclarativeScene(task)
    gripper = GripperControlConfig.load(CONFIG_ROOT / "esi_gripper.json")
    session = ESISession(task.source_path, esi_root=ESI_ROOT, grasp_mode=gripper.grasp_mode,
                         **adapter.observation_settings())
    session.scene_adapter = adapter
    session.loaded_task = task
    session.public_task_text = task.task_text
    session.standby_until_agent = False
    session.agent_observation_config = ObservationConfig.load(CONFIG_ROOT / "esi_agent_observation.json")
    session.performance = PerformanceCounters()
    session.reuse_step_observations = session.serialization_cache = True
    session.reset()
    return session, task


def measure(alias, gpu, destination):
    from common.io import write_json
    from .fixture_interactions import observe_interaction
    from .fixture_observations import observe

    session, task = open_fixture(alias, gpu, destination)
    out = destination / alias
    try:
        if (out / "choice.json").is_file():
            from .scene_release import observe_fixture
            observe_fixture(session, task, out)
            return out / "calibration.json"
        write_json(out / "observations.json", observe(session, task))
        interaction = observe_interaction(session, task, out)
        if interaction is not None:
            write_json(out / "interaction.json", interaction)
    finally:
        session.close()
    return out / "observations.json"
