"""Run in the pinned Isaac Lab environment; this does not launch physics."""

import importlib.util

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        importlib.util.find_spec("isaaclab") is None, reason="Isaac Lab not installed"
    ),
]


def test_registered_tasks_configure_ten_motors_and_two_feet():
    import gymnasium as gym

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.parameters import JOINT_NAMES, MOTOR_ARMATURE
    from doublefeet_rl.tasks.env_cfg import DoubleFeetStandEnvCfg, DoubleFeetWalkEnvCfg

    for task, cls in (("Stand", DoubleFeetStandEnvCfg), ("Walk", DoubleFeetWalkEnvCfg)):
        assert gym.spec(f"DoubleFeet-{task}-v0")
        cfg = cls()
        cfg.validate()
        assert cfg.actions.joint_pos.joint_names == list(JOINT_NAMES)
        assert cfg.scene.robot.actuators["motors"].armature == MOTOR_ARMATURE
        assert cfg.scene.height_scanner is None
        assert cfg.observations.policy.history_length == 5
        assert cfg.observations.critic.history_length == 0
        assert cfg.commands.gait is not None
        assert cfg.sim.dt * cfg.decimation == pytest.approx(0.02)
        assert cfg.sim.physics.default.num_substeps == 1
        assert cfg.sim.physics.newton_mjwarp.num_substeps == 1
        assert cfg.sim.physics.default.solver_cfg.nconmax == 300
        cfg.play_mode()
        assert not cfg.observations.policy.enable_corruption


def test_gait_reset_accepts_all_native_manager_index_types():
    from types import SimpleNamespace

    import torch

    from doublefeet_rl.tasks.mdp.gait import BipedGaitCommand, BipedGaitCommandCfg

    # Real command/config code, with only the scene-free environment attributes it needs.
    env = SimpleNamespace(num_envs=4, device="cpu")
    term = BipedGaitCommand(BipedGaitCommandCfg(), env)
    for ids in (None, slice(None), [1, 3], torch.tensor([0, 2]), []):
        term.phase[:] = -1.0
        term.command_counter[:] = 0
        selected = torch.arange(4) if ids is None else torch.arange(4)[ids]
        term.reset(ids)
        expected = torch.zeros(4, dtype=torch.long)
        expected[selected] = 1
        assert torch.equal(term.command_counter, expected)
        assert ((term.phase[selected] >= 0) & (term.phase[selected] < 1)).all()
        assert (term.phase[expected == 0] == -1).all()


def test_track_preview_preserves_arena_and_does_not_mutate_training_tasks():
    import gymnasium as gym

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.arena import SPEC
    from doublefeet_rl.tasks.env_cfg import DoubleFeetStandEnvCfg
    from doublefeet_rl.tasks.track_env_cfg import DoubleFeetTrackPreviewEnvCfg

    assert gym.spec("DoubleFeet-Track-Preview-v0")
    cfg = DoubleFeetTrackPreviewEnvCfg()
    cfg.validate()
    assert cfg.scene.terrain is None
    assert cfg.scene.robot.init_state.pos[:2] == SPEC.spawn_xy
    assert cfg.events.reset_base.params["pose_range"] == {}
    assert cfg.scene.track.prim_path == "{ENV_REGEX_NS}/Track"
    assert cfg.scene.copy().track is not None
    copied = cfg.copy()
    assert copied.scene.terrain is None
    assert copied.scene.track is not None
    assert copied.scene is not cfg.scene
    assert cfg.scene.terrain is None
    cfg.play_mode()
    assert cfg.scene.num_envs == 1
    assert not cfg.observations.policy.enable_corruption
    baseline = DoubleFeetStandEnvCfg()
    assert baseline.scene.num_envs == 256
    assert baseline.scene.terrain is not None
    assert baseline.scene.robot.init_state.pos[:2] == (0.0, 0.0)


def test_line_follow_config_copy_keeps_sensors_rewards_and_interface():
    import gymnasium as gym

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.tasks.line_env_cfg import DoubleFeetLineFollowEnvCfg

    assert gym.spec("DoubleFeet-LineFollow-v0")
    cfg = DoubleFeetLineFollowEnvCfg()
    cfg.validate()
    assert cfg.scene.terrain is None
    assert cfg.scene.line_camera.width == 160
    assert cfg.sim.dt * cfg.sim.render_interval == pytest.approx(0.04)
    assert cfg.scene.imu is not None
    assert cfg.commands.base_velocity.target_speed == 0.06
    assert cfg.observations.policy.history_length == 5
    cfg.scene.num_envs = 7
    copied = cfg.copy()
    copied.validate()
    assert copied.scene.num_envs == 7
    assert copied.rewards.constant_speed.weight == 3.0
    assert copied.terminations.line_lost is not None
    assert copied.scene.line_camera is not cfg.scene.line_camera
    copied.play_mode()
    assert copied.scene.num_envs == 1
    assert copied.events.reset_base.params["randomize"] is False
    assert cfg.scene.num_envs == 7
