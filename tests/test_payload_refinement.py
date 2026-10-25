"""A refinement changes declared training inputs, never the acceptance gate."""

from copy import deepcopy
from pathlib import Path

import pytest
from tools.refine_payload import (
    assess,
    audit_training_config,
    evaluation_plan,
    overrides,
    policy_noise_overrides,
    training_overrides,
)
from tools.train_payload import walk_overrides
from tools.validate_stability import OVERRIDES


def test_yaw_ablation_changes_only_reward_not_motor_gait_or_camera():
    usd = Path('/tmp/loaded.usd')
    for line in (False, True):
        baseline = [*OVERRIDES, 'env.scene.robot.spawn.usd_path=' + str(usd)] if line else (
            walk_overrides(usd))
        changed = overrides(usd, 2.0, line=line)
        assert len(changed) == len(baseline)
        delta = [(a, b) for a, b in zip(baseline, changed, strict=True) if a != b]
        assert delta == [('env.rewards.yaw_error.weight=-1.0',
                          'env.rewards.yaw_error.weight=-2.0')]


@pytest.mark.parametrize('weight', [0, -1, 5, float('nan'), float('inf')])
def test_bad_yaw_weight_rejected(weight):
    with pytest.raises(ValueError):
        overrides('/tmp/test.usd', weight)


def test_overflow_changes_only_its_weight_and_keeps_exact_default():
    old = overrides('/tmp/test.usd', 2)
    new = overrides('/tmp/test.usd', 2, overflow_weight=200)
    assert [(a, b) for a, b in zip(old, new, strict=True) if a != b] == [
        ('env.rewards.action_overflow.weight=-100', 'env.rewards.action_overflow.weight=-200')]
    assert old == overrides('/tmp/test.usd', 2, overflow_weight=100.0)


def test_training_noise_is_actor_only_and_preserves_default_overrides():
    old = overrides('/tmp/test.usd', 2.5, overflow_weight=200)
    assert training_overrides('/tmp/test.usd', 2.5, overflow_weight=200) == old
    assert policy_noise_overrides(1) == []
    new = training_overrides('/tmp/test.usd', 2.5, overflow_weight=200, noise_scale=2)
    assert new == old + policy_noise_overrides(2)
    assert len(new) == len(old) + 8
    assert all(s.startswith('env.observations.policy.') for s in new[len(old):])
    assert policy_noise_overrides(2) == [
        f'env.observations.policy.{term}.noise.n_{bound}={sign * amplitude}'
        for term, amplitude in (('base_ang_vel', .1), ('projected_gravity', .04),
                                ('joint_pos', .01), ('joint_vel', .2))
        for bound, sign in (('min', -1), ('max', 1))]


@pytest.mark.parametrize('scale', [0, -1, .99, 3.01, float('nan'), float('inf'), True])
def test_invalid_training_noise_scale_rejected(scale):
    with pytest.raises(ValueError, match='noise scale'):
        policy_noise_overrides(scale)


def test_known_noise_failures_are_extra_regressions_not_changed_normal_tests():
    kwargs = {'overflow_weight': 200, 'extra_line_seeds': [2411],
              'far_consistency_gate': .35, 'direction_filter': True}
    old = evaluation_plan('/tmp/test.usd', 2.5, 2900, 'development', **kwargs)
    new = evaluation_plan('/tmp/test.usd', 2.5, 2900, 'development',
                          noise_regression_seeds=[3101, 3102], **kwargs)
    assert new[:len(old)] == old
    assert len(new) == 13 and sum(c['num_envs'] for c in new) == 152
    assert {c['seed'] for c in new if c['group'] == 'holdout'} == {2901, 2902, 2903, 2911, 2912}
    for c, seed in zip(new[len(old):], [3101, 3102], strict=True):
        assert c['group'] == 'regression_noise2x' and c['seed'] == seed
        assert c['seconds'] == 150 and c['minimum_laps'] == 1 and c['num_envs'] == 8
        assert c['overrides'] == old[-1]['overrides'] + policy_noise_overrides(2)
        assert assess(c, example_report(c), '/tmp/model.pt')['passed'] == 8
    delivery = evaluation_plan('/tmp/test.usd', 2.5, 3200, 'delivery')
    stress = next(c for c in delivery if c['group'] == 'observation_noise2x')
    assert stress['overrides'] == delivery[0]['overrides'] + policy_noise_overrides(2)


@pytest.mark.parametrize('seeds', [[3101, 3101], [-1], [2911], [2999], [1.5], [True]])
def test_noise_regression_seeds_are_valid_and_outside_holdout(seeds):
    with pytest.raises(ValueError, match='Noise regression'):
        evaluation_plan('/tmp/test.usd', 2.5, 2900, 'development', noise_regression_seeds=seeds)


def test_delivery_matrix_cannot_add_noise_regressions():
    with pytest.raises(ValueError, match='Noise regression'):
        evaluation_plan('/tmp/test.usd', 2.5, 3200, 'delivery', noise_regression_seeds=[3101])


@pytest.mark.integration
@pytest.mark.parametrize('scale', [1, 2])
def test_native_training_noise_audit_preserves_actor_history_and_clean_critic(scale):
    pytest.importorskip('isaaclab_tasks')
    usd = Path('/tmp/test.usd').resolve()
    setup = training_overrides(usd, 2.5, overflow_weight=200, noise_scale=scale)
    audit = audit_training_config(setup, usd, scale)
    assert audit['actor_noise_scale'] == scale
    assert audit['actor_corruption'] and not audit['critic_corruption']
    assert audit['history_length'] == 5 and audit['joint_velocity_scale'] == .05
    assert audit['actor_noise_bounds']['base_ang_vel'] == [-.05 * scale, .05 * scale]


@pytest.mark.parametrize('weight', [0, -1, 501, float('nan'), float('inf')])
def test_bad_overflow_weight_rejected(weight):
    with pytest.raises(ValueError):
        overrides('/tmp/test.usd', 2, overflow_weight=weight)


def test_known_line_failure_is_regression_not_holdout_and_trace_is_provenance():
    plan = evaluation_plan('/tmp/test.usd', 2, 2500, 'development', overflow_weight=200,
                           extra_line_seeds=[2411], far_consistency_gate=.35)
    assert len(plan) == 11
    case = next(c for c in plan if c['seed'] == 2411)
    assert case['group'] == 'regression'
    assert {c['seed'] for c in plan if c['group'] == 'holdout'} == {2501, 2502, 2503, 2511, 2512}
    vision = 'env.commands.base_velocity.tracker_far_consistency_gate=0.35'
    assert all((vision in c['overrides']) == ('LineFollow' in c['task']) for c in plan)
    assert all('env.rewards.action_overflow.weight=-200' in c['overrides'] for c in plan)
    report = example_report(case)
    case['camera_trace_directory'] = '/tmp/trace'
    with pytest.raises(ValueError, match='provenance'):
        assess(case, report, '/tmp/model.pt')
    report['camera_trace_directory'] = '/tmp/trace'
    assert assess(case, report, '/tmp/model.pt')['passed'] == 8


@pytest.mark.parametrize('seeds', [[2411, 2411], [2011], [2112], [-1], [2511], [2599], [1.5]])
def test_extra_line_seeds_cannot_duplicate_or_contaminate_holdout(seeds):
    with pytest.raises(ValueError, match='regression'):
        evaluation_plan('/tmp/test.usd', 2, 2500, 'development', extra_line_seeds=seeds)


def test_delivery_matrix_cannot_be_modified_with_extra_regressions():
    with pytest.raises(ValueError, match='regression'):
        evaluation_plan('/tmp/test.usd', 2, 3100, 'delivery', extra_line_seeds=[2411])


def test_direction_ablation_only_changes_line_overrides_not_walk_or_cases():
    kwargs = {'overflow_weight': 200, 'far_consistency_gate': .35, 'extra_line_seeds': [2411]}
    old = evaluation_plan('/tmp/test.usd', 2.5, 2700, 'development', **kwargs)
    new = evaluation_plan('/tmp/test.usd', 2.5, 2700, 'development',
                          direction_filter=True, **kwargs)
    for a, b in zip(old, new, strict=True):
        extra = ['env.commands.base_velocity.tracker_direction_filter=True'] if (
            'LineFollow' in a['task']) else []
        assert b == a | {'overrides': a['overrides'] + extra}
    assert overrides('/tmp/test.usd', 2.5, direction_filter=True) == overrides('/tmp/test.usd', 2.5)


@pytest.mark.parametrize('enabled', ['True', 1, None])
def test_refinement_direction_filter_requires_boolean(enabled):
    with pytest.raises(ValueError, match='bool'):
        overrides('/tmp/test.usd', 2.5, direction_filter=enabled)


def test_development_retains_known_failure_and_has_new_holdouts():
    plan = evaluation_plan('/tmp/test.usd', 2, 2400, 'development')
    assert len(plan) == 10 and len({c['name'] for c in plan}) == 10
    assert sum(c['num_envs'] for c in plan if 'Walk' in c['task']) == 96
    assert sum(c['num_envs'] for c in plan if 'LineFollow' in c['task']) == 32
    assert {c['seed'] for c in plan if c['group'] == 'holdout'} == {2401, 2402, 2403, 2411, 2412}
    assert next(c for c in plan if c['seed'] == 2112)['group'] == 'regression'


def test_delivery_has_four_lap_long_run_and_paired_stress():
    plan = evaluation_plan('/tmp/test.usd', 2, 3100, 'delivery')
    assert len(plan) == 13 and sum(c['num_envs'] for c in plan) == 104
    long = next(c for c in plan if c['group'] == 'long')
    assert long['seconds'] == 600 and long['minimum_laps'] == 4
    stress = [c for c in plan if c['group'] in ('initial_offset', 'observation_noise2x')]
    assert len(stress) == 4 and {c['seed'] for c in stress} == {3101, 3102}
    assert all(c['seconds'] == 150 for c in plan if c is not long)


@pytest.mark.parametrize('seed_base,suite', [(2100, 'development'), (2401, 'development'),
                                           (2400, 'unknown')])
def test_invalid_plan_rejected(seed_base, suite):
    with pytest.raises(ValueError):
        evaluation_plan('/tmp/test.usd', 2, seed_base, suite)


def example_report(case):
    n = case['num_envs']
    return {'task': case['task'], 'checkpoint': '/tmp/model.pt', 'seed': case['seed'],
            'requested_seconds': case['seconds'], 'num_envs': n,
            'observations_corruption': True, 'policy_deterministic': True,
            'overrides': case['overrides'], 'survivors': n,
            'first_episode_seconds': [case['seconds']] * n,
            'first_episode_failures': [[] for _ in range(n)],
            'full_laps': [4] * n,
            'per_environment': [{'index': i, 'line_failures': [], 'stage_failures': []}
                                for i in range(n)]}


def test_long_gate_never_substitutes_one_lap_for_four_or_ignores_failure():
    case = next(c for c in evaluation_plan('/tmp/test.usd', 2, 3100, 'delivery')
                if c['group'] == 'long')
    report = example_report(case)
    assert assess(case, report, '/tmp/model.pt')['passed'] == 8
    report['full_laps'][1] = 1
    report['per_environment'][3]['line_failures'] = ['yaw_rate_rmse_rad_s']
    report['first_episode_failures'][5] = ['line_lost']
    report['first_episode_seconds'][5] = 95
    assert assess(case, report, '/tmp/model.pt')['passed'] == 5
    wrong = deepcopy(report)
    wrong['checkpoint'] = '/tmp/wrong.pt'
    with pytest.raises(ValueError, match='provenance'):
        assess(case, wrong, '/tmp/model.pt')
    report['full_laps'][0] = float('nan')
    with pytest.raises(ValueError, match='lap'):
        assess(case, report, '/tmp/model.pt')
