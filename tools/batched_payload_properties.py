"""Read and verify every replicated body's full mass/CoM/inertia after integration."""

import re

import numpy as np

from doublefeet_rl.payload_inertia import tensor_from_principal


def body_indices(labels, names, count, mapping, solver_shape):
    """Resolve labels and native mapping; do not assume contiguous or offset body order."""
    newton = {name: np.full(count, -1, dtype=int) for name in names}
    for index, label in enumerate(labels):
        name = label.rsplit("/", 1)[-1]
        if name not in newton:
            continue
        match = re.search(r"/envs/env_(\d+)/Robot/", label)
        assert match, label
        world = int(match.group(1))
        assert 0 <= world < count and newton[name][world] == -1
        newton[name][world] = index
    assert all((indices >= 0).all() for indices in newton.values())
    assert len(solver_shape) == 2 and solver_shape[0] == count
    slots = solver_shape[1]
    mapping = np.asarray(mapping).reshape(-1)
    solver = {}
    for name, indices in newton.items():
        if mapping.size == slots:
            positions = np.flatnonzero(mapping == indices[0])
            assert len(positions) == 1
            solver[name] = np.arange(count) * slots + positions[0]
        else:
            assert mapping.size == count * slots
            positions = [np.flatnonzero(mapping == index) for index in indices]
            assert all(len(p) == 1 for p in positions)
            solver[name] = np.array([p[0] for p in positions])
        assert np.array_equal(solver[name] // slots, np.arange(count))
    return newton, solver


def read_batched_properties(env, metadata, *, properties_by_world=None):
    robot = env.scene["robot"]
    model, solver = env.sim.physics_manager.get_model(), env.sim.physics_manager._solver
    names, count = list(robot.body_names), env.num_envs
    expected = metadata["bodies_after"]
    assert set(names) == set(expected)
    by_world = [expected] * count if properties_by_world is None else properties_by_world
    assert len(by_world) == count and all(set(row) == set(expected) for row in by_world)
    smass = solver.mjw_model.body_mass.numpy()
    ni, si = body_indices(
        model.body_label, names, count, solver.mjc_body_to_newton.numpy(), smass.shape
    )
    public = dict(
        mass=robot.data.body_mass.torch.cpu().numpy(),
        com=robot.data.body_com_pos_b.torch.cpu().numpy(),
        inertia=robot.data.body_inertia.torch.cpu().numpy().reshape(count, len(names), 3, 3),
    )
    newton = dict(
        mass=model.body_mass.numpy().reshape(-1),
        com=model.body_com.numpy().reshape(-1, 3),
        inertia=model.body_inertia.numpy().reshape(-1, 3, 3),
    )
    mjwarp = dict(
        mass=smass.reshape(-1),
        com=solver.mjw_model.body_ipos.numpy().reshape(-1, 3),
        diagonal=solver.mjw_model.body_inertia.numpy().reshape(-1, 3),
        quat=solver.mjw_model.body_iquat.numpy().reshape(-1, 4),
    )
    bodies = {}
    for i, name in enumerate(names):
        targets = [row[name] for row in by_world]
        target_mass = np.array([t["mass_kg"] for t in targets])
        target_com = np.array([t["com_m"] for t in targets])
        tensors = np.stack(
            [
                tensor_from_principal(t["diagonal_inertia_kg_m2"], t["principal_axes_xyzw"])
                for t in targets
            ]
        )
        mass = public["mass"][:, i]
        if name == "base_link":
            assert (np.abs(mass - target_mass) <= 0.100001).all()
        else:
            np.testing.assert_allclose(mass, target_mass, rtol=1e-5, atol=1e-7)
        actual = {
            "articulation": {k: v[:, i] for k, v in public.items()},
            "newton": {k: v[ni[name]] for k, v in newton.items()},
            "mjwarp": dict(
                mass=mjwarp["mass"][si[name]],
                com=mjwarp["com"][si[name]],
                inertia=np.stack(
                    [
                        tensor_from_principal(d, q[[1, 2, 3, 0]])
                        for d, q in zip(
                            mjwarp["diagonal"][si[name]], mjwarp["quat"][si[name]], strict=True
                        )
                    ]
                ),
            ),
        }
        bodies[name] = {}
        for backend, values in actual.items():
            np.testing.assert_allclose(values["mass"], mass, rtol=1e-5, atol=1e-7)
            np.testing.assert_allclose(values["com"], target_com, rtol=1e-5, atol=1e-7)
            np.testing.assert_allclose(values["inertia"], tensors, rtol=2e-4, atol=2e-9)
            bodies[name][backend] = {k: v.tolist() for k, v in values.items()}
    return dict(
        num_envs=count,
        bodies=bodies,
        all_full_tensors_and_com_verified=True,
        mass_variation_inertia_held_fixed=True,
        varying_payload_distribution=properties_by_world is not None,
        hardware_qualified=False,
    )
