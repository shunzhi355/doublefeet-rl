"""External task entry point; registration uses lazy config strings."""

import gymnasium as gym

for name, config in (
    ("Stand", "DoubleFeetStandEnvCfg"),
    ("Walk", "DoubleFeetWalkEnvCfg"),
):
    gym.register(
        id=f"DoubleFeet-{name}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "default_agent": "rsl_rl",
            "env_cfg_entry_point": f"doublefeet_rl.tasks.env_cfg:{config}",
            "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.ppo_cfg:DoubleFeetPPORunnerCfg",
        },
    )

gym.register(
    id="DoubleFeet-Track-Preview-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": ("doublefeet_rl.tasks.track_env_cfg:DoubleFeetTrackPreviewEnvCfg"),
        "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.ppo_cfg:DoubleFeetPPORunnerCfg",
    },
)

gym.register(
    id="DoubleFeet-LineFollow-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": "doublefeet_rl.tasks.line_env_cfg:DoubleFeetLineFollowEnvCfg",
        "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.ppo_cfg:DoubleFeetPPORunnerCfg",
    },
)
