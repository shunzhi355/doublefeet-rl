"""Frozen exposed OFF/ON contact-force cases; original walk gates are inherited."""

from pathlib import PurePosixPath

from tools.refine_payload import overrides, policy_noise_overrides


def contact_force_cases(assets):
    settings = [*overrides(PurePosixPath(assets)/'centered_full_box.usd', 2.5, yaw=0., overflow_weight=200),
                *policy_noise_overrides(2), 'env.events.push_robot=null']
    return [dict(name=f'force_{mode}_seed{seed}', mode=mode,
        group='exposed_contact_force_diagnostic', task='DoubleFeet-MemoryRobustWalk-v5',
        seed=seed, seconds=30, num_envs=16, minimum_laps=0, overrides=list(settings))
        for seed in (119, 120, 121, 122) for mode in ('off', 'on')]
