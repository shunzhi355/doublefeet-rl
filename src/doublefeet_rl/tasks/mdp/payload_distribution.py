"""Startup-only native CoM/full-inertia assignment; mass and all other domains retained."""

import numpy as np
import torch
from isaaclab.managers import ManagerTermBase

from doublefeet_rl.inertia_mixture import CASE_NAMES, METADATA_HASHES, load_specs, stratified_cases
from doublefeet_rl.payload_inertia import tensor_from_principal
from doublefeet_rl.robustness import (
    endpoint_lag_cohort,
    imu_action_lag_cohort,
    upper_gyro_lag_cohort,
)
from doublefeet_rl.tasks.mdp.robustness import _nominal


class PayloadDistributionMixture(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.specs = load_specs(cfg.params["metadata_directory"])
        self.robot = env.scene["robot"]
        self.base_id = self.robot.body_names.index("base_link")
        self.case_index = None
        self.case_names, self.metadata_sha256 = CASE_NAMES, METADATA_HASHES

    def __call__(self, env, env_ids, metadata_directory):
        del metadata_directory
        assert self.case_index is None, "Startup-only all-world assignment"
        if env_ids is not None:
            actual_ids = torch.as_tensor(env_ids, device=env.device)
            assert torch.equal(actual_ids, torch.arange(env.num_envs, device=env.device))
        cpu_rng = torch.get_rng_state().clone()
        cuda_rng = torch.cuda.get_rng_state(env.device).clone()
        nominal = _nominal(env)
        material = env.event_manager.get_term_cfg("physics_material").func
        assert material.sampled_mu.shape == (env.num_envs,)
        self.case_index, self.stratum_key = stratified_cases(
            [
                nominal,
                material.lower_mu_cohort,
                material.endpoint_mu_cohort,
                imu_action_lag_cohort(
                    nominal, env.cfg.imu_action_lag_focus, env.cfg.imu_action_lag_upper_only
                ),
                endpoint_lag_cohort(nominal, env.cfg.endpoint_imu_action_lag_focus),
                upper_gyro_lag_cohort(nominal, env.cfg.upper_gyro_lag_focus),
            ]
        )
        bodies = [spec["bodies_after"]["base_link"] for spec in self.specs]
        com = torch.tensor([b["com_m"] for b in bodies], device=env.device, dtype=torch.float32)
        tensors = torch.as_tensor(
            np.stack(
                [
                    tensor_from_principal(b["diagonal_inertia_kg_m2"], b["principal_axes_xyzw"])
                    for b in bodies
                ]
            ),
            device=env.device,
            dtype=torch.float32,
        )
        mass_before = self.robot.data.body_mass.torch.clone()
        body_ids = torch.tensor([self.base_id], device=env.device, dtype=torch.int32)
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int32)
        self.robot.set_coms_index(
            coms=com[self.case_index][:, None].contiguous(), body_ids=body_ids, env_ids=ids
        )
        self.robot.set_inertias_index(
            inertias=tensors[self.case_index].reshape(env.num_envs, 1, 9).contiguous(),
            body_ids=body_ids,
            env_ids=ids,
        )
        torch.testing.assert_close(self.robot.data.body_mass.torch, mass_before, rtol=0, atol=0)
        assert torch.equal(cpu_rng, torch.get_rng_state())
        assert torch.equal(cuda_rng, torch.cuda.get_rng_state(env.device))
        self.mass_unchanged = self.rng_unchanged = True
