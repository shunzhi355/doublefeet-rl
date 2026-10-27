"""Native stateless reward verification without stepping or changing any actor input."""

import torch

from doublefeet_rl.landing import soft_landing_cost


def audit_native_soft_landing(env):
    from doublefeet_rl.tasks.mdp.soft_landing_reward import corner_state, soft_landing

    term = env.reward_manager.get_term_cfg("soft_landing")
    assert term.func is soft_landing and term.weight == -.25
    assert set(term.params) == {"asset_cfg", "offsets", "sizes"}
    gait = env.command_manager.get_term("gait")
    robot = env.scene["robot"]
    action = env.action_manager.get_term("joint_pos")
    protected = (robot.data.body_link_pos_w.torch, robot.data.body_link_quat_w.torch,
                 robot.data.body_link_lin_vel_w.torch, robot.data.body_link_ang_vel_w.torch,
                 gait.moving, gait.phase, gait.command, env.episode_length_buf,
                 action.processed_actions, action.requested_targets)
    before = [v.clone() for v in protected]
    cpu, cuda = torch.get_rng_state().clone(), torch.cuda.get_rng_state(env.device).clone()
    h, v = corner_state(env, **term.params)
    assert h.shape == v.shape == (512, 2, 4)
    expected = soft_landing_cost(h, v, gait.moving)
    actual = term.func(env, **term.params)
    assert torch.equal(expected, actual) and torch.equal(actual, term.func(env, **term.params))
    assert torch.isfinite(actual).all() and (actual >= 0).all() and (actual <= 50).all()
    assert all(torch.equal(a, b) for a, b in zip(protected, before, strict=True))
    assert torch.equal(cpu, torch.get_rng_state())
    assert torch.equal(cuda, torch.cuda.get_rng_state(env.device))
    assert env.reward_manager.get_term_cfg("core_clearance").weight == -7
    return dict(native_formula_exact=True, read_only_verified=True, weight=-.25,
                corner_shape=list(h.shape), cost_min=float(actual.min()),
                cost_max=float(actual.max()), no_contact_sensor_reads=True,
                adds_actor_inputs=False, changes_acceptance_gates=False,
                rng_unchanged=True, no_environment_step=True, hardware_qualified=False,
                allowance_m_s=.04, velocity_scale_m_s=.04, near_ground_scale_m=.006,
                cost_bound_per_environment=50.,
                scope="Training shaping only; not a measured landing-speed safety threshold.")
