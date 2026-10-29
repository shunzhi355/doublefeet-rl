"""External task entry point; registration uses lazy config strings."""

import gymnasium as gym

gym.register(
    id='DoubleFeet-ParentAnchoredRealForceWalk-v17',
    entry_point='doublefeet_rl.real_force_env:RealForceEnv',
    disable_env_checker=True,
    kwargs={
        'default_agent': 'rsl_rl',
        'env_cfg_entry_point': 'doublefeet_rl.tasks.real_force_env_cfg:RealForceCycleWalkEnvCfg',
        'rsl_rl_cfg_entry_point': 'doublefeet_rl.tasks.parent_anchor_cfg:ParentAnchorRunnerCfg',
    },
)

gym.register(
    id='DoubleFeet-RealForceCycleWalk-v16',
    entry_point='doublefeet_rl.real_force_env:RealForceEnv',
    disable_env_checker=True,
    kwargs={
        'default_agent': 'rsl_rl',
        'env_cfg_entry_point': 'doublefeet_rl.tasks.real_force_env_cfg:RealForceCycleWalkEnvCfg',
        'rsl_rl_cfg_entry_point': 'doublefeet_rl.tasks.action_memory_env_cfg:MemoryPPORunnerCfg',
    },
)

for name, config in (
    ('PrivilegedWalk', 'LongPrivilegedWalkEnvCfg'),
    ('CommandWalk', 'LongNominalWalkEnvCfg'),
    ('RobustWalk', 'LongRobustWalkEnvCfg'),
    ('LineFollow', 'LongNominalLineEnvCfg'),
    ('RobustLineFollow', 'LongRobustLineEnvCfg'),
):
    gym.register(
        id=f'DoubleFeet-LongMemory{name}-v15',
        entry_point='isaaclab.envs:ManagerBasedRLEnv',
        disable_env_checker=True,
        kwargs={
            'default_agent': 'rsl_rl',
            'env_cfg_entry_point': f'doublefeet_rl.tasks.long_history_env_cfg:{config}',
            'rsl_rl_cfg_entry_point': 'doublefeet_rl.tasks.long_history_env_cfg:LongPPORunnerCfg',
        },
    )

gym.register(
    id="DoubleFeet-PrivilegedMemoryWalk-v14",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": (
            "doublefeet_rl.tasks.privileged_critic_env_cfg:PrivilegedMemoryWalkEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            "doublefeet_rl.tasks.privileged_critic_env_cfg:PrivilegedPPORunnerCfg"
        ),
    },
)

gym.register(
    id="DoubleFeet-CycleStateMemoryWalk-v13",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": (
            "doublefeet_rl.tasks.cycle_critic_env_cfg:CycleStateMemoryWalkEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            "doublefeet_rl.tasks.cycle_critic_env_cfg:CycleStatePPORunnerCfg"
        ),
    },
)

gym.register(
    id="DoubleFeet-CycleDriftMemoryWalk-v12",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": (
            "doublefeet_rl.tasks.cycle_drift_env_cfg:CycleDriftMemoryWalkEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.action_memory_env_cfg:MemoryPPORunnerCfg",
    },
)

gym.register(
    id="DoubleFeet-InertiaMixtureMemoryWalk-v11",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": (
            "doublefeet_rl.tasks.inertia_mixture_env_cfg:InertiaMixtureMemoryWalkEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.action_memory_env_cfg:MemoryPPORunnerCfg",
    },
)

gym.register(
    id="DoubleFeet-SoftLandingMemoryWalk-v10",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": (
            "doublefeet_rl.tasks.soft_landing_env_cfg:SoftLandingMemoryWalkEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.action_memory_env_cfg:MemoryPPORunnerCfg",
    },
)

gym.register(
    id="DoubleFeet-YawChangeMemoryWalk-v9",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": "doublefeet_rl.tasks.yaw_change_env_cfg:YawChangeMemoryWalkEnvCfg",
        "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.action_memory_env_cfg:MemoryPPORunnerCfg",
    },
)

gym.register(
    id="DoubleFeet-SupportYaw15MemoryWalk-v8",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": (
            "doublefeet_rl.tasks.support_yaw15_env_cfg:SupportYaw15MemoryWalkEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.action_memory_env_cfg:MemoryPPORunnerCfg",
    },
)

gym.register(
    id="DoubleFeet-SupportYawMemoryWalk-v7",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": "doublefeet_rl.tasks.support_yaw_env_cfg:SupportYawMemoryWalkEnvCfg",
        "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.action_memory_env_cfg:MemoryPPORunnerCfg",
    },
)

gym.register(
    id="DoubleFeet-AlignedMemoryWalk-v6",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": "doublefeet_rl.tasks.aligned_env_cfg:AlignedMemoryWalkEnvCfg",
        "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.action_memory_env_cfg:MemoryPPORunnerCfg",
    },
)

for name, config in (
    ("MemoryBarrierWalk", "MemoryBarrierWalkEnvCfg"),
    ("MemoryRobustWalk", "MemoryRobustWalkEnvCfg"),
    ("MemoryRobustLineFollow", "MemoryRobustLineEnvCfg"),
    ("MemoryCommandWalk", "MemoryNominalWalkEnvCfg"),
    ("MemoryLineFollow", "MemoryNominalLineEnvCfg"),
):
    gym.register(
        id=f"DoubleFeet-{name}-v5",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "default_agent": "rsl_rl",
            "env_cfg_entry_point": f"doublefeet_rl.tasks.action_memory_env_cfg:{config}",
            "rsl_rl_cfg_entry_point": (
                "doublefeet_rl.tasks.action_memory_env_cfg:MemoryPPORunnerCfg"
            ),
        },
    )

gym.register(
    id="DoubleFeet-BarrierWalk-v4",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": "doublefeet_rl.tasks.barrier_env_cfg:DoubleFeetBarrierWalkEnvCfg",
        "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.smooth_env_cfg:SymmetricPPORunnerCfg",
    },
)

gym.register(
    id="DoubleFeet-SettledRecovery-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": (
            "doublefeet_rl.tasks.recovery_env_cfg:" "DoubleFeetHoldingRecoveryEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            "doublefeet_rl.tasks.recovery_env_cfg:" "HoldingRecoveryPPORunnerCfg"
        ),
    },
)

gym.register(
    id="DoubleFeet-SettledRecovery-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": (
            "doublefeet_rl.tasks.recovery_env_cfg:DoubleFeetSettledRecoveryEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.recovery_env_cfg:RecoveryPPORunnerCfg",
    },
)

gym.register(
    id="DoubleFeet-Recovery-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": "doublefeet_rl.tasks.recovery_env_cfg:DoubleFeetRecoveryEnvCfg",
        "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.recovery_env_cfg:RecoveryPPORunnerCfg",
    },
)

for name, config in (
    ("RobustWalk", "DoubleFeetRobustWalkEnvCfg"),
    ("RobustLineFollow", "DoubleFeetRobustLineEnvCfg"),
):
    gym.register(
        id=f"DoubleFeet-{name}-v3",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "default_agent": "rsl_rl",
            "env_cfg_entry_point": f"doublefeet_rl.tasks.robust_env_cfg:{config}",
            "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.smooth_env_cfg:SymmetricPPORunnerCfg",
        },
    )

for name, config in (
    ("CommandWalk", "DoubleFeetCommandWalkEnvCfg"),
    ("LineFollow", "DoubleFeetCommandLineEnvCfg"),
):
    gym.register(
        id=f"DoubleFeet-{name}-v2",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "default_agent": "rsl_rl",
            "env_cfg_entry_point": f"doublefeet_rl.tasks.command_env_cfg:{config}",
            "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.smooth_env_cfg:SymmetricPPORunnerCfg",
        },
    )

gym.register(
    id="DoubleFeet-ClearLineFollow-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": (
            "doublefeet_rl.tasks.clear_line_env_cfg:DoubleFeetClearLineFollowEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.smooth_env_cfg:SymmetricPPORunnerCfg",
    },
)

gym.register(
    id="DoubleFeet-ClearStep-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": "doublefeet_rl.tasks.smooth_env_cfg:DoubleFeetClearStepEnvCfg",
        "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.smooth_env_cfg:SymmetricPPORunnerCfg",
    },
)

gym.register(
    id="DoubleFeet-SymmetricWalk-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": "doublefeet_rl.tasks.smooth_env_cfg:DoubleFeetBalancedWalkEnvCfg",
        "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.smooth_env_cfg:SymmetricPPORunnerCfg",
    },
)

for name, config in (
    ("SmoothWalk", "DoubleFeetSmoothWalkEnvCfg"),
    ("BalancedWalk", "DoubleFeetBalancedWalkEnvCfg"),
    ("LineFollow", "DoubleFeetSmoothLineEnvCfg"),
):
    gym.register(
        id=f"DoubleFeet-{name}-v1",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "default_agent": "rsl_rl",
            "env_cfg_entry_point": f"doublefeet_rl.tasks.smooth_env_cfg:{config}",
            "rsl_rl_cfg_entry_point": "doublefeet_rl.tasks.smooth_env_cfg:SmoothPPORunnerCfg",
        },
    )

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
