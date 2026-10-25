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
    assert cfg.scene.line_camera.update_latest_camera_pose is True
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


def test_smooth_tasks_copy_preserves_sensor_filter_and_reward_overrides():
    from doublefeet_rl.tasks.smooth_env_cfg import (
        DoubleFeetBalancedWalkEnvCfg,
        DoubleFeetClearStepEnvCfg,
        DoubleFeetSmoothLineEnvCfg,
        DoubleFeetSmoothWalkEnvCfg,
        SmoothPPORunnerCfg,
        SymmetricPPORunnerCfg,
    )

    for cls in (
        DoubleFeetSmoothWalkEnvCfg,
        DoubleFeetSmoothLineEnvCfg,
        DoubleFeetBalancedWalkEnvCfg,
        DoubleFeetClearStepEnvCfg,
    ):
        cfg = cls()
        cfg.validate()
        cfg.scene.num_envs = 7
        cfg.actions.joint_pos.max_target_rate = 1.5
        cfg.rewards.clearance.weight = -0.23
        assert cfg.rewards.yaw_error.weight == 0
        cfg.rewards.yaw_error.weight = -0.3
        assert cfg.rewards.forward_error.weight == 0
        cfg.rewards.forward_error.weight = -0.5
        assert cfg.rewards.action_overflow.params["margin"] == 0.9
        cfg.rewards.action_overflow.params["margin"] = 0.8
        copied = cfg.copy()
        copied.validate()
        assert copied.scene.num_envs == 7
        assert copied.scene.imu is not None
        assert copied.scene.ahrs_reference is not None
        assert copied.actions.joint_pos.max_target_rate == 1.5
        assert copied.rewards.clearance.weight == -0.23
        assert copied.rewards.yaw_error.weight == -0.3
        assert copied.rewards.forward_error.weight == -0.5
        assert copied.rewards.action_overflow.params["margin"] == 0.8
        assert copied.rewards.action_overflow.weight == (
            -5.0 if cls is DoubleFeetClearStepEnvCfg else -0.5
        )
        if cls is DoubleFeetBalancedWalkEnvCfg:
            assert copied.rewards.track_lin_vel.params["lateral_std"] == 0.08
        if cls is DoubleFeetClearStepEnvCfg:
            assert copied.rewards.clearance.params["tolerance"] == 0.004
            assert copied.commands.gait.clearance_m == (0.006, 0.006)
            assert copied.rewards.action_overflow.weight == -5.0
    agent = SmoothPPORunnerCfg()
    agent.algorithm.learning_rate = 1e-4
    assert agent.copy().algorithm.learning_rate == 1e-4
    symmetric = SymmetricPPORunnerCfg()
    assert symmetric.algorithm.symmetry_cfg.use_mirror_loss
    assert not symmetric.algorithm.symmetry_cfg.use_data_augmentation
    assert symmetric.copy().algorithm.symmetry_cfg.mirror_loss_coeff == 0.5
    assert SmoothPPORunnerCfg().algorithm.symmetry_cfg is None


def test_smooth_action_reset_clears_filter_history_only_for_selected_robots():
    from types import SimpleNamespace

    import torch

    from doublefeet_rl.tasks.mdp.smooth_motion import SmoothJointPositionAction

    for ids in (None, [1, 3], torch.tensor([0, 2]), slice(1, 3)):
        action = object.__new__(SmoothJointPositionAction)
        positions = torch.arange(40).reshape(4, 10).float() * 0.001
        action._asset = SimpleNamespace(
            data=SimpleNamespace(joint_pos=SimpleNamespace(torch=positions))
        )
        action._joint_ids = slice(None)
        action._raw_actions = torch.ones(4, 10)
        action._processed_actions = torch.full((4, 10), 0.5)
        action.requested_targets = torch.full((4, 10), -0.5)
        action.reset(ids)
        selected = torch.arange(4) if ids is None else torch.arange(4)[ids]
        torch.testing.assert_close(action._processed_actions[selected], positions[selected])
        torch.testing.assert_close(action.requested_targets[selected], positions[selected])
        assert action._raw_actions[selected].count_nonzero() == 0
        unselected = torch.ones(4, dtype=torch.bool)
        unselected[selected] = False
        assert (action._processed_actions[unselected] == 0.5).all()
        assert (action.requested_targets[unselected] == -0.5).all()


def test_clear_line_reuses_locomotion_rewards_and_preserves_overrides():
    from dataclasses import fields

    import gymnasium as gym

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.tasks.clear_line_env_cfg import DoubleFeetClearLineFollowEnvCfg
    from doublefeet_rl.tasks.smooth_env_cfg import (
        DoubleFeetClearStepEnvCfg,
        DoubleFeetSmoothLineEnvCfg,
    )

    assert gym.spec("DoubleFeet-ClearLineFollow-v1")
    cfg = DoubleFeetClearLineFollowEnvCfg()
    cfg.validate()
    straight = DoubleFeetClearStepEnvCfg()
    for field in fields(straight.rewards):
        a = getattr(cfg.rewards, field.name)
        b = getattr(straight.rewards, field.name)
        if a is not None:
            assert a.func is b.func
            assert a.weight == b.weight
    assert cfg.commands.gait.clearance_m == (0.006, 0.006)
    assert cfg.rewards.track_lin_vel.params["lateral_std"] == 0.08
    assert cfg.rewards.constant_speed.weight == 0
    assert cfg.rewards.centered_progress.weight == 2
    assert cfg.scene.line_camera is not None
    assert cfg.scene.imu is not None
    assert cfg.scene.ahrs_reference is not None
    assert cfg.terminations.line_lost is not None
    cfg.commands.base_velocity.target_speed = 0.045
    cfg.rewards.track_ang_vel.params["std"] = 0.08
    cfg.rewards.clearance.weight = -1.2
    copied = cfg.copy()
    copied.validate()
    assert copied.commands.base_velocity.target_speed == 0.045
    assert copied.rewards.track_ang_vel.params["std"] == 0.08
    assert copied.rewards.clearance.weight == -1.2
    assert DoubleFeetClearStepEnvCfg().rewards.clearance.weight == -1
    assert DoubleFeetSmoothLineEnvCfg().rewards.clearance.weight == -0.3


def test_yaw_reward_tracks_the_command_instead_of_penalising_all_turns():
    from types import SimpleNamespace

    import torch

    from doublefeet_rl.tasks.mdp.smooth_motion import yaw_tracking_error

    commands = torch.tensor([[0.03, 0, 0.1], [0.03, 0, -0.1]])
    measured = torch.tensor([[0, 0, 0.1], [0, 0, -0.02]])
    env = SimpleNamespace(
        scene={
            "robot": SimpleNamespace(
                data=SimpleNamespace(root_link_ang_vel_b=SimpleNamespace(torch=measured))
            )
        },
        command_manager=SimpleNamespace(get_command=lambda name: commands),
    )
    torch.testing.assert_close(yaw_tracking_error(env), torch.tensor([0.0, 1.0]))


def test_action_margin_penalty_starts_earlier_without_changing_the_target_bound():
    from types import SimpleNamespace

    import torch

    from doublefeet_rl.tasks.mdp.smooth_motion import action_overflow

    raw = torch.tensor([[0.0, 0.85, -0.85, 1.0, -1.0]])
    env = SimpleNamespace(action_manager=SimpleNamespace(action=raw))
    before = raw.clone()
    assert action_overflow(env, margin=0.8) > action_overflow(env, margin=0.9)
    torch.testing.assert_close(raw, before)


def test_forward_reward_matches_body_forward_speed_and_ignores_lateral_transfer():
    from types import SimpleNamespace

    import torch

    from doublefeet_rl.tasks.mdp.smooth_motion import forward_tracking_error

    command = torch.tensor([[0.06, 0, 0], [0.06, 0, 0], [0.06, 0, 0]])
    velocity = torch.tensor([[0.06, 0.15, 0], [0.03, -0.15, 0], [0.09, 0.15, 0]])
    env = SimpleNamespace(
        scene={
            "robot": SimpleNamespace(
                data=SimpleNamespace(root_link_lin_vel_b=SimpleNamespace(torch=velocity))
            )
        },
        command_manager=SimpleNamespace(get_command=lambda name: command),
    )
    torch.testing.assert_close(forward_tracking_error(env), torch.tensor([0.0, 1.0, 1.0]))


def test_v2_command_units_copy_and_legacy_contract_are_separate():
    import gymnasium as gym

    import doublefeet_rl.tasks  # noqa: F401
    from doublefeet_rl.parameters import COMMAND_SCALE_V2
    from doublefeet_rl.tasks.clear_line_env_cfg import DoubleFeetClearLineFollowEnvCfg
    from doublefeet_rl.tasks.command_env_cfg import (
        DoubleFeetCommandLineEnvCfg,
        DoubleFeetCommandWalkEnvCfg,
    )
    from doublefeet_rl.tasks.smooth_env_cfg import DoubleFeetClearStepEnvCfg

    for name, cls in (
        ("CommandWalk", DoubleFeetCommandWalkEnvCfg),
        ("LineFollow", DoubleFeetCommandLineEnvCfg),
    ):
        assert gym.spec(f"DoubleFeet-{name}-v2")
        cfg = cls()
        cfg.validate()
        for group in (cfg.observations.policy, cfg.observations.critic):
            assert group.velocity_commands.scale == COMMAND_SCALE_V2
        cfg.scene.num_envs = 7
        cfg.rewards.yaw_error.weight = -0.3
        cfg.observations.policy.velocity_commands.scale = (10.0, 10.0, 2.0)
        copied = cfg.copy()
        copied.validate()
        assert copied.scene.num_envs == 7
        assert copied.rewards.yaw_error.weight == -0.3
        assert copied.observations.policy.velocity_commands.scale == (10.0, 10.0, 2.0)
        assert copied.observations.critic.velocity_commands.scale == COMMAND_SCALE_V2
        assert copied.actions.joint_pos.max_target_rate == 2.0
        if name == "LineFollow":
            assert copied.scene.line_camera is not None
            assert copied.scene.line_camera.update_latest_camera_pose is True
            assert copied.terminations.line_lost is not None
    for cls in (DoubleFeetClearStepEnvCfg, DoubleFeetClearLineFollowEnvCfg):
        cfg = cls()
        assert cfg.observations.policy.velocity_commands.scale is None
        assert cfg.observations.critic.velocity_commands.scale is None


def test_native_exploration_range_is_opt_in_and_survives_config_copy():
    from doublefeet_rl.tasks.smooth_env_cfg import SymmetricPPORunnerCfg

    agent = SymmetricPPORunnerCfg()
    assert agent.actor.distribution_cfg.std_range == (1e-6, 1e6)
    agent.actor.distribution_cfg.std_range = (0.04, 0.2)
    copied = agent.copy()
    assert copied.actor.distribution_cfg.std_range == (0.04, 0.2)
    assert copied.to_dict()["actor"]["distribution_cfg"]["std_range"] == (0.04, 0.2)
    assert SymmetricPPORunnerCfg().actor.distribution_cfg.std_range == (1e-6, 1e6)


def test_ground_pursuit_is_opt_in_and_uses_only_image_calibration_and_ahrs():
    import math
    from types import SimpleNamespace

    import torch

    from doublefeet_rl.tasks.line_env_cfg import DoubleFeetLineFollowEnvCfg
    from doublefeet_rl.tasks.mdp.line_follow import CameraVelocityCommand

    cfg = DoubleFeetLineFollowEnvCfg()
    assert cfg.commands.base_velocity.steering_mode == "image_p"
    cfg.commands.base_velocity.steering_mode = "ground_pursuit"
    assert cfg.copy().commands.base_velocity.steering_mode == "ground_pursuit"
    assert cfg.commands.base_velocity.tracker_max_jump is None
    assert cfg.commands.base_velocity.tracker_far_consistency_gate is None
    cfg.commands.base_velocity.tracker_far_consistency_gate = 0.35
    assert cfg.copy().commands.base_velocity.tracker_far_consistency_gate == 0.35
    cfg.commands.base_velocity.tracker_max_jump = 0.2
    assert cfg.copy().commands.base_velocity.tracker_max_jump == 0.2
    image = torch.full((2, 120, 160, 3), 240, dtype=torch.uint8)
    image[:, :, 79:82] = 10
    gravity = torch.tensor([[0.0, 0, -1]]).expand(2, -1).clone()
    intrinsic = torch.tensor([[160 / 1.5, 0.0, 80], [0, 160 / 1.5, 60], [0, 0, 1]])
    camera = SimpleNamespace(
        cfg=SimpleNamespace(offset=SimpleNamespace(
            convention="world", pos=(0.05, 0, 0.07),
            rot=(0, math.sin(math.radians(20)), 0, math.cos(math.radians(20))),
        )),
        data=SimpleNamespace(output={"rgb": SimpleNamespace(torch=image)},
                             intrinsic_matrices=SimpleNamespace(torch=intrinsic)),
    )
    # No robot, track geometry, position, heading or linear velocity is available.
    env = SimpleNamespace(num_envs=2, device="cpu", step_dt=0.02, common_step_counter=2,
                          scene={"line_camera": camera, "ahrs_reference": SimpleNamespace(
                              data=SimpleNamespace(projected_gravity_b=SimpleNamespace(torch=gravity))
                          )})
    command = CameraVelocityCommand(cfg.commands.base_velocity, env)
    command._resample_command(torch.arange(2))
    command._update_command()
    assert command.ground_target_valid.all()
    assert (command.command[:, 0] > 0).all()
    assert command.command[:, 2].abs().max() < 1e-6
    command.cfg.pursuit_use_raw_far = True
    assert command.cfg.copy().pursuit_use_raw_far is True
    assert command.cfg.pursuit_yaw_gain == 1
    command.cfg.pursuit_yaw_gain = 1.1
    assert command.cfg.copy().pursuit_yaw_gain == 1.1
    image[:] = 240
    for row, x in [(93, 80), (69, 100), (45, 130)]:
        image[:, row - 1:row + 2, x - 1:x + 2] = 10
    command.tracker.reset([0, 1])
    command._update_command()
    torch.testing.assert_close(command.pursuit_image_far, command.tracker.previous[:, -1])
    assert not torch.allclose(command.pursuit_image_far, command.far)
    gravity.zero_()
    command._update_command()
    command._update_command()
    assert not command.ground_target_valid.any()
    assert command.command[:, 0].count_nonzero() == 0
    assert (command.lost_time > 0).all()


def test_loaded_sampler_bounds_do_not_change_deterministic_actions():
    import torch
    from rsl_rl.modules import GaussianDistribution

    legacy = GaussianDistribution(10, init_std=0.2)
    bounded = GaussianDistribution(10, init_std=0.2, std_range=(0.04, 0.2))
    learned = torch.tensor([0.018, 0.017, 0.012, 0.045, 0.021, 0.019, 0.011, 0.045, 0.37, 0.36])
    with torch.no_grad():
        legacy.std_param.copy_(learned)
    bounded.load_state_dict(legacy.state_dict())
    mean = torch.linspace(-1.2, 1.2, 30).reshape(3, 10)
    legacy.update(mean)
    bounded.update(mean)
    torch.testing.assert_close(legacy.std, learned.expand_as(mean))
    torch.testing.assert_close(bounded.std, learned.clamp(0.04, 0.2).expand_as(mean))
    torch.testing.assert_close(
        bounded.deterministic_output(mean), legacy.deterministic_output(mean)
    )
    torch.testing.assert_close(bounded.as_deterministic_output_module()(mean), mean)
    # Checkpoint tensors are not rewritten: the range is a sampler configuration.
    torch.testing.assert_close(bounded.std_param, learned)


def test_roi_direction_filter_is_opt_in_and_survives_config_copy():
    from doublefeet_rl.tasks.line_env_cfg import DoubleFeetLineFollowEnvCfg

    cfg = DoubleFeetLineFollowEnvCfg()
    assert cfg.commands.base_velocity.tracker_direction_filter is False
    cfg.commands.base_velocity.tracker_direction_filter = True
    copied = cfg.copy()
    copied.validate()
    assert copied.commands.base_velocity.tracker_direction_filter is True
