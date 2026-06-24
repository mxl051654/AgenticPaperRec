"""Environment implementations for mini-SWE-agent."""

import copy
import importlib

from miniagent import Environment

_ENVIRONMENT_MAPPING = {
    "docker": "miniagent.environments.docker.DockerEnvironment",
    "singularity": "miniagent.environments.singularity.SingularityEnvironment",
    "local": "miniagent.environments.local.LocalEnvironment",
    "noop": "miniagent.environments.noop.NoopEnvironment",
    "validation": "miniagent.environments.validation.ValidationEnvironment",
    "swerex_docker": "miniagent.environments.extra.swerex_docker.SwerexDockerEnvironment",
    "swerex_modal": "miniagent.environments.extra.swerex_modal.SwerexModalEnvironment",
    "bubblewrap": "miniagent.environments.extra.bubblewrap.BubblewrapEnvironment",
    "contree": "miniagent.environments.extra.contree.ContreeEnvironment",
    "multi_if": "miniagent.tasks.multi_if.tools.MultiIFEnvironment",
    "itracker": "miniagent.environments.instruction_tracker.InstructionTrackerEnvironment",
    "itracker-auto": "miniagent.environments.instruction_tracker.InstructionTrackerEnvironment",
    "itracker-cot-auto": "miniagent.environments.instruction_tracker.InstructionTrackerEnvironment",
    "graphif": "miniagent.environments.graphif.GraphIFEnvironment",
    "graphif-auto": "miniagent.environments.graphif.GraphIFEnvironment",
    "memoryos": "miniagent.environments.memoryos.MemoryosEnvironment",
    "memory_context": "miniagent.environments.memoryos.MemoryosEnvironment",
    "turing": "miniagent.environments.turing_env.TuringEnvironment",
    "turing-auto": "miniagent.environments.turing_env.TuringEnvironment",
    "lit_search": "miniagent.environments.lit_search.LitSearchEnvironment",
}


def get_environment_class(spec: str) -> type[Environment]:
    full_path = _ENVIRONMENT_MAPPING.get(spec, spec)
    try:
        module_name, class_name = full_path.rsplit(".", 1)
        module = importlib.import_module(module_name)
        return getattr(module, class_name)
    except (ValueError, ImportError, AttributeError):
        msg = f"Unknown environment type: {spec} (resolved to {full_path}, available: {_ENVIRONMENT_MAPPING})"
        raise ValueError(msg)


def get_environment(config: dict, *, default_type: str = "") -> Environment:
    config = copy.deepcopy(config)
    environment_class = config.pop("environment_class", default_type)
    return get_environment_class(environment_class)(**config)
