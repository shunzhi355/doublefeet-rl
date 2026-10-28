import copy
import importlib.util
from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch
from test_command_scaling import checkpoint_fixture
from tools.cycle_critic_checkpoint import (
    expand_cycle_checkpoint,
    moment_state,
)
from tools.learning_rate_checks import assert_exact_tree

from doublefeet_rl.action_memory import expand_checkpoint
from doublefeet_rl.command_scaling import mlp_output
from doublefeet_rl.cycle_critic import (
    critic_cycle_observation,
    mirror_cycle_critic,
    ordered_cycle_state,
)
from doublefeet_rl.cycle_drift import CycleMeanError, cycle_drift_cost


def checkpoint():
    value, _ = expand_checkpoint(checkpoint_fixture())
    value["optimizer_state_dict"] = {
        "state": {
            0: {"step": torch.tensor(12000.), "exp_avg": torch.ones(128, 270),
                "exp_avg_sq": torch.full((128, 270), .2)},
            8: {"step": torch.tensor(12000.), "exp_avg": torch.full((128, 47), .3),
                "exp_avg_sq": torch.full((128, 47), .4)},
        },
        "param_groups": [{"lr": 1.5e-5, "params": [0, 8], "betas": (.9, .999)}],
    }
    return value


def test_reward_history_distinguishes_old_critic_alias_and_is_read_only():
    window = CycleMeanError(2)
    for tick in range(1, 51):
        window.update(torch.tensor([0., .006]), tick)
    # Same present47 observation is compatible with different past error queues.
    window.update(torch.zeros(2), 51)
    before = copy.deepcopy(window)
    rng = torch.get_rng_state().clone()
    state = ordered_cycle_state(window)
    assert state.shape == (2, 51) and state[0, -1] == state[1, -1] == 1
    assert state[1, 0] == .006 and state[1, -2] == 0
    assert not state[0, :-1].any()
    cost = cycle_drift_cost(window.mean, window.count, torch.ones(2, dtype=torch.bool))
    assert cost[0] == 0 and cost[1] > 3
    assert torch.equal(rng, torch.get_rng_state())
    state.zero_()
    for name in ("history", "count", "mean"):
        assert torch.equal(getattr(window, name), getattr(before, name))
    assert window.index == before.index and window.step == before.step


def test_state_order_and_partial_reset_follow_the_real_finite_queue():
    window = CycleMeanError(3)
    expected = [[], [], []]
    for step in range(1, 143):
        if step == 73:
            window.reset(torch.tensor([1]))
            expected[1] = []
        error = torch.tensor([step, -step, 2*step], dtype=torch.float32) / 1000
        window.update(error, step)
        for i in range(3):
            expected[i].append(float(error[i]))
            expected[i] = expected[i][-50:]
        actual = ordered_cycle_state(window)
        for i in range(3):
            torch.testing.assert_close(actual[i, :50], torch.tensor(
                [0.]*(50-len(expected[i])) + expected[i]
            ), rtol=0, atol=0)
            assert actual[i, -1] == len(expected[i])/50


def test_bootstrap_shape_and_reward_manager_reads_do_not_update_window():
    env = SimpleNamespace(num_envs=2, device="cpu")
    assert critic_cycle_observation(env).shape == (2, 51)
    window = CycleMeanError(2)
    window.update(torch.ones(2), 1)
    env.reward_manager = SimpleNamespace(
        get_term_cfg=lambda name: SimpleNamespace(func=SimpleNamespace(window=window))
    )
    a, b = critic_cycle_observation(env), critic_cycle_observation(env)
    assert torch.equal(a, b) and window.step == 1 and window.count.tolist() == [1, 1]


def test_critic_mirror_negates_error_history_keeps_fill_and_is_an_involution():
    x = torch.arange(3*98, dtype=torch.float32).reshape(3, 98)/100
    mirrored = mirror_cycle_critic(x)
    assert torch.equal(mirrored[:, 47:97], -x[:, 47:97])
    assert torch.equal(mirrored[:, 97:], x[:, 97:])
    assert torch.equal(mirror_cycle_critic(mirrored), x)
    with pytest.raises(ValueError):
        mirror_cycle_critic(torch.zeros(2, 47))


def test_embedding_preserves_actor_old_columns_all_adam_steps_and_rng():
    original = checkpoint()
    snapshot = copy.deepcopy(original)
    rng = torch.get_rng_state().clone()
    expanded = expand_cycle_checkpoint(original)
    assert_exact_tree(original, snapshot)
    assert_exact_tree(original["actor_state_dict"], expanded["actor_state_dict"])
    assert torch.equal(rng, torch.get_rng_state())
    assert expanded["critic_state_dict"]["mlp.0.weight"].shape == (128, 98)
    assert not expanded["critic_state_dict"]["mlp.0.weight"][:, 47:].any()
    old, new = moment_state(original, 47), moment_state(expanded, 98)
    assert torch.equal(old["step"], new["step"])
    for name in ("exp_avg", "exp_avg_sq"):
        assert torch.equal(new[name][:, :47], old[name]) and not new[name][:, 47:].any()
    generator = torch.Generator().manual_seed(5281)
    x = torch.randn(30, 98, generator=generator, dtype=torch.float64)
    a = {k: v.double() for k, v in original["critic_state_dict"].items()}
    b = {k: v.double() for k, v in expanded["critic_state_dict"].items()}
    torch.testing.assert_close(mlp_output(a, x[:, :47]), mlp_output(b, x), atol=1e-12, rtol=0)


def test_actor_only_loading_keeps_full_training_critic_and_rejects_unknown_contract(tmp_path):
    from tools.inference_loading import load_inference_checkpoint

    trained = expand_cycle_checkpoint(checkpoint())
    trained["critic_state_dict"]["mlp.0.weight"][:, 47:] = .7
    original = copy.deepcopy(trained)
    loaded = []
    runner = SimpleNamespace(alg=SimpleNamespace(
        _raw_actor=SimpleNamespace(state_dict=lambda: checkpoint()["actor_state_dict"],
                                   load_state_dict=lambda state, strict: loaded.append(state)),
        _raw_critic=SimpleNamespace(state_dict=lambda: checkpoint()["critic_state_dict"]),
    ))
    def load(path, load_cfg):
        assert load_cfg == dict(actor=True, critic=False, optimizer=False,
                                iteration=False, rnd=False)
        loaded.append(torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"])
    runner.load = load
    path = tmp_path/"trained.pt"
    torch.save(trained, path)
    rng = torch.get_rng_state().clone()
    result = load_inference_checkpoint(runner, path)
    assert_exact_tree(trained, original)
    assert_exact_tree(loaded[0], trained["actor_state_dict"])
    assert torch.equal(rng, torch.get_rng_state())
    assert result["actor_only"] and not result["optimizer_loaded"]
    trained["infos"] = {"critic_dimension": 49}
    torch.save(trained, path)
    with pytest.raises(ValueError, match="Unsupported"):
        load_inference_checkpoint(runner, path)
    trained["infos"] = None  # Native RSL terminal saves omit optional infos.
    torch.save(trained, path)
    assert load_inference_checkpoint(runner, path)["actor_only"]
    bad = checkpoint()
    bad["optimizer_state_dict"]["state"][9] = copy.deepcopy(bad["optimizer_state_dict"]["state"][8])
    with pytest.raises(ValueError, match="unambiguous"):
        expand_cycle_checkpoint(bad)


def test_legacy_critic_uses_unchanged_native_full_loading(tmp_path):
    from tools.inference_loading import load_inference_checkpoint

    source = checkpoint()
    path = tmp_path/"legacy.pt"
    torch.save(source, path)
    calls = []
    runner = SimpleNamespace(alg=SimpleNamespace(_raw_critic=SimpleNamespace(
        state_dict=lambda: source["critic_state_dict"]
    )), load=lambda path, **kwargs: calls.append((path, kwargs)))
    assert load_inference_checkpoint(runner, path) is None
    assert calls == [(str(path), {})]


def test_new_training_option_requires_complete_review_before_file_access(monkeypatch):
    import sys

    from tools.train_distributed_payload import main

    monkeypatch.setattr(sys, "argv", ["train", "--name", "unused", "--contrast-review", "unused",
                                     "--native-test-log", "unused", "--cycle-drift",
                                     "--cycle-state-critic"])
    with pytest.raises(SystemExit):
        main()


def test_new_physical_probe_task_requires_distribution_metadata_before_simulation(
    monkeypatch, tmp_path, capsys,
):
    import sys

    from tools.probe_robustness import main

    monkeypatch.setattr(sys, "argv", ["probe", "--task", "DoubleFeet-CycleStateMemoryWalk-v13",
                                     "--output", str(tmp_path/"unused.json")])
    with pytest.raises(SystemExit):
        main()
    assert "requires its three reviewed metadata files" in capsys.readouterr().err
    assert not (tmp_path/"unused.json").exists()


def test_native_probe_rejects_existing_state_sidecar_before_simulator_import(monkeypatch, tmp_path):
    import sys

    from tools.probe_cycle_critic import main

    output = tmp_path/"probe.json"
    output.with_suffix(".npz").touch()
    monkeypatch.setattr(sys, "argv", ["probe", "--source-checkpoint", "unused",
        "--source-sha256", "unused", "--checkpoint", "unused", "--checkpoint-sha256", "unused",
        "--output", str(output)])
    with pytest.raises(SystemExit):
        main()
    assert not output.exists()


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="Native stack required")
def test_v13_changes_only_critic_terms_and_corresponding_mirror_adapter():
    from isaaclab_tasks.utils import resolve_task_config
    from test_support_yaw_focus import assert_cfg_equal
    from tools.train_distributed_payload import setup

    import doublefeet_rl.tasks  # noqa: F401

    overrides = ["physics=newton_mjwarp", *setup("full.usd")[1]]
    old, old_agent = resolve_task_config("DoubleFeet-CycleDriftMemoryWalk-v12",
                                       "rsl_rl_cfg_entry_point", overrides=overrides)
    new, agent = resolve_task_config("DoubleFeet-CycleStateMemoryWalk-v13",
                                   "rsl_rl_cfg_entry_point", overrides=overrides)
    for field in fields(old):
        if field.name != "observations":
            assert_cfg_equal(getattr(old, field.name), getattr(new, field.name))
    assert_cfg_equal(old.observations.policy, new.observations.policy)
    for field in fields(old.observations.critic):
        assert_cfg_equal(getattr(old.observations.critic, field.name),
                         getattr(new.observations.critic, field.name))
    assert new.observations.critic.cycle_state.func is critic_cycle_observation
    agent.algorithm.symmetry_cfg.data_augmentation_func = (
        old_agent.algorithm.symmetry_cfg.data_augmentation_func
    )
    assert {f.name for f in fields(agent)} == {f.name for f in fields(old_agent)}
    for field in fields(old_agent):
        assert_cfg_equal(getattr(agent, field.name), getattr(old_agent, field.name))
    assert new.rewards.cycle_lateral_drift.weight == -.25
