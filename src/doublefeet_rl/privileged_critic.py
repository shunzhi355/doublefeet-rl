"""Training-only208 state: old47, reward51, requests50, summary2, domain53, contact5."""

import torch

from doublefeet_rl.action_memory import mirror_memory_observation
from doublefeet_rl.cycle_critic import mirror_cycle_critic
from doublefeet_rl.symmetry import MOTOR_SWAP, mirror_motors

PRIVILEGED_CRITIC_DIM = 208
DOMAIN_DIM = 53
CONTACT_DIM = 5


def encode_domain(raw):
    """Normalize actual sampled properties; no inferred or nominal domain labels."""
    inertia = raw['inertia']
    compact = torch.stack([inertia[:, i, j] for i, j in
                           ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))], -1)/.005
    result = torch.cat((compact, raw['mass'][:, None]/1.3-1,
        (raw['mu'][:, None]-.8)/.3, raw['stiffness']/8-1, raw['damping']/.15-1,
        raw['motor_effort_limit']/1.6671305-1, raw['motor_velocity_limit']/5.235987756-1,
        raw['action_delay'][:, None].to(inertia.dtype),
        raw['measurement_delays'].to(inertia.dtype)), -1)
    if result.shape != (len(inertia), DOMAIN_DIM):
        raise ValueError('Expected53 actual domain values')
    return result


def encode_contact(raw):
    return torch.cat(((raw['height'][:, None]-.18127281)/.01,
                      raw['minimum_clearance']/.01, raw['foot_force']/20), -1)


def domain_raw(env):
    robot = env.scene['robot']
    base = robot.body_names.index('base_link')
    motor = robot.actuators['motors']
    terms = dict(zip(env.observation_manager.active_terms['policy'],
                     env.observation_manager._group_obs_term_cfgs['policy'], strict=True))
    result = dict(inertia=robot.data.body_inertia.torch.reshape(
        env.num_envs, len(robot.body_names), 3, 3)[:, base],
        mass=robot.data.body_mass.torch[:, base],
        mu=env.event_manager.get_term_cfg('physics_material').func.sampled_mu,
        action_delay=env.action_manager.get_term('joint_pos').transport.delay,
        measurement_delays=torch.stack([terms[name].func.buffer.delay for name in
            ('base_ang_vel', 'projected_gravity', 'joint_pos', 'joint_vel')], -1))
    result.update({name: getattr(motor, name) for name in
                   ('stiffness', 'damping', 'motor_effort_limit', 'motor_velocity_limit')})
    return result


def contact_raw(env):
    from doublefeet_rl.tasks.mdp.rewards import sole_minimum_height

    cfg = env.reward_manager.get_term_cfg('support').params['sensor_cfg']
    sole = env.reward_manager.get_term_cfg('clearance').params
    return dict(height=env.scene['robot'].data.root_link_pos_w.torch[:, 2]
                - env.scene.env_origins[:, 2],
        foot_force=env.scene.sensors[cfg.name].data.net_normal_forces_w.torch[
            :, cfg.body_ids].norm(dim=-1),
        minimum_clearance=sole_minimum_height(
            env, sole['asset_cfg'], sole['offsets'], sole['sizes']))


def critic_domain(env):
    if getattr(env, 'reward_manager', None) is None:
        return torch.zeros(env.num_envs, DOMAIN_DIM, device=env.device)
    return encode_domain(domain_raw(env))


def critic_contact(env):
    if getattr(env, 'reward_manager', None) is None:
        return torch.zeros(env.num_envs, CONTACT_DIM, device=env.device)
    return encode_contact(contact_raw(env))


def critic_cycle_summary(env):
    if getattr(env, 'reward_manager', None) is None:
        return torch.zeros(env.num_envs, 2, device=env.device)
    term = env.reward_manager.get_term_cfg('cycle_lateral_drift').func
    return torch.stack((term.window.mean/.003, term.cost/25), -1)


def mirror_privileged_critic(value):
    if value.shape[-1] != PRIVILEGED_CRITIC_DIM:
        raise ValueError('Privileged critic requires208 values')
    domain = value[..., 150:203].clone()
    domain[..., :6] *= domain.new_tensor([1, 1, 1, -1, 1, -1])
    for start in (8, 18, 28, 38):
        domain[..., start:start+10] = value[..., 150+start:160+start][..., list(MOTOR_SWAP)]
    contact = value[..., 203:208]
    return torch.cat((mirror_cycle_critic(value[..., :98]),
        mirror_motors(value[..., 98:148].reshape(*value.shape[:-1], 5, 10)).flatten(-2),
        -value[..., 148:149], value[..., 149:150], domain,
        contact[..., [0, 2, 1, 4, 3]]), -1)


def augment_privileged_mirror(env, obs=None, actions=None):
    """Existing actor-only mirror prior; never assumes mirrored value targets agree."""
    del env
    augmented = None
    if obs is not None:
        if set(obs.keys()) != {'policy', 'critic'}:
            raise ValueError('Unexpected observation groups')
        mirrored = obs.clone()
        mirrored['policy'] = mirror_memory_observation(obs['policy'])
        mirrored['critic'] = mirror_privileged_critic(obs['critic'])
        augmented = torch.cat([obs, mirrored], dim=0)
    controls = torch.cat([actions, mirror_motors(actions)], dim=0) if actions is not None else None
    return augmented, controls
