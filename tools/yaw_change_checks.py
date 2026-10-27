"""No-step native reward wiring/reset audit; separate from policy qualification."""

import torch


def audit_native_yaw_change(env):
    from doublefeet_rl.tasks.mdp.yaw_change_reward import BodyYawChange

    term = env.reward_manager.get_term_cfg("yaw_change")
    assert isinstance(term.func, BodyYawChange) and term.weight == -.1 and not term.params
    history = term.func.history
    velocity = env.scene["robot"].data.root_link_ang_vel_b.torch
    protected = (velocity, env.episode_length_buf, env.action_manager.action,
                 env.command_manager.get_command("base_velocity"))
    snapshots = [x.clone() for x in protected]
    cpu_rng, cuda_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
    term.func.reset()
    first = term.func(env)
    assert first.shape == (env.num_envs,) and torch.equal(first, torch.zeros_like(first))
    previous, steps = history.previous.clone(), history.steps.clone()
    again = term.func(env)
    assert torch.equal(first, again) and torch.equal(history.previous, previous)
    assert torch.equal(history.steps, steps) and history.ready.all()
    assert torch.equal(previous, velocity[:, 2])
    term.func.reset([0])
    assert not history.ready[0] and history.ready[1:].all()
    assert history.steps[0] == -1 and history.previous[0] == 0
    assert torch.equal(history.previous[1:], previous[1:])
    assert torch.equal(history.steps[1:], steps[1:])
    assert torch.equal(term.func(env), first)
    term.func.reset()
    assert not history.ready.any() and not history.previous.any() and not history.cached.any()
    assert (history.steps == -1).all()
    assert all(torch.equal(a, b) for a, b in zip(protected, snapshots, strict=True))
    assert torch.equal(cpu_rng, torch.get_rng_state())
    assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
    return dict(native_term_registered=True, weight=-.1, normalization_rad_s=.02, cap=25.,
        initial_and_post_reset_sample_zero=True, repeated_same_step_cached=True,
        selected_reset_isolated=True, environment_inputs_unchanged=True, rng_unchanged=True,
        no_environment_step_or_optimizer_update=True, no_actor_input_added=True,
        scope="Wiring/reset only; dynamic nonzero differences tested separately. No safety claim.")
