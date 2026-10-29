"""Same v16 physical task, with an explicit training-only parent action anchor."""

from copy import deepcopy
from dataclasses import fields

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg

from doublefeet_rl.tasks.action_memory_env_cfg import MemoryPPORunnerCfg


@configclass
class ParentAnchorAlgorithmCfg(RslRlPpoAlgorithmCfg):
    parent_anchor_coefficient: float = .05
    parent_anchor_std: float = .03


@configclass
class ParentAnchorRunnerCfg(MemoryPPORunnerCfg):
    algorithm = ParentAnchorAlgorithmCfg(**{
        field.name:deepcopy(getattr(MemoryPPORunnerCfg.algorithm,field.name))
        for field in fields(MemoryPPORunnerCfg.algorithm) if field.init and field.name!='class_name'
    },class_name='doublefeet_rl.anchored_ppo:ParentAnchoredPPO')
