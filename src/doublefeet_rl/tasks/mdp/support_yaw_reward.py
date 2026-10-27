"""Read-only training reward adapter; the actor does not receive contact force."""

from doublefeet_rl.support_yaw import support_yaw_cost
from doublefeet_rl.tasks.mdp.aligned_rewards import state


def support_yaw_error(env, sensor_cfg, command_name="base_velocity", tolerance=0.06,
                      extra_fraction=0.1, lead_steps=1):
    command = env.command_manager.get_command(command_name)[:, 2]
    velocity = env.scene["robot"].data.root_link_ang_vel_b.torch[:, 2]
    force = (env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w.torch
             [:, sensor_cfg.body_ids].norm(dim=-1))
    _, _, desired = state(env, lead_steps)
    return support_yaw_cost(velocity - command, force, desired, tolerance, extra_fraction)
