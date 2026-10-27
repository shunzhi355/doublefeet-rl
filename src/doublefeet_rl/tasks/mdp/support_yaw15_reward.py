"""Read-only fixed15% training reward adapter; force never enters the actor."""

from doublefeet_rl.support_yaw15 import support_yaw15_cost
from doublefeet_rl.tasks.mdp.aligned_rewards import state


def support_yaw15_error(env, sensor_cfg, command_name="base_velocity", tolerance=0.06,
                        lead_steps=1):
    command = env.command_manager.get_command(command_name)[:, 2]
    velocity = env.scene["robot"].data.root_link_ang_vel_b.torch[:, 2]
    force = (env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w.torch
             [:, sensor_cfg.body_ids].norm(dim=-1))
    _, _, desired = state(env, lead_steps)
    return support_yaw15_cost(velocity - command, force, desired, tolerance)
