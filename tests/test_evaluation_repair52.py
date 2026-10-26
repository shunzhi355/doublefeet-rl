import copy
from pathlib import Path

import pytest
from tools.archive_experiment import extra_checkpoint
from tools.finish_robust_evaluation52 import evaluation_command, repair_plan
from tools.refine_payload import overrides, policy_noise_overrides
from tools.train_payload import sha
from tools.train_robustness import observation_task, training_setup


def original_fixture():
    usd = Path('/frozen/payload.usd')
    original = dict(training_task='DoubleFeet-AlignedMemoryWalk-v6', cases=[],
                    training_overrides=training_setup('half_gyro_small_step', usd)[1])
    for name, task, count, seconds, seed in [
        ('mixed_walk', 'DoubleFeet-RobustWalk-v3', 16, 30, 3301),
        ('nominal_walk', 'DoubleFeet-CommandWalk-v2', 16, 30, 3302),
        ('mixed_line', 'DoubleFeet-RobustLineFollow-v3', 8, 150, 3311),
        ('nominal_line', 'DoubleFeet-LineFollow-v2', 8, 150, 3312)]:
        original['cases'].append(dict(name=name, task=observation_task(task, memory=True),
            num_envs=count, seconds=seconds, seed=seed,
            overrides=[*overrides(usd, 2.5, line='line' in name, yaw=0, overflow_weight=200),
                       *(policy_noise_overrides(2) if name.startswith('mixed') else [])]))
    return original


def test_repair_changes_only_auxiliary_count_and_asset_paths_not_formal48():
    original = original_fixture()
    before = copy.deepcopy(original)
    smoke, formal = repair_plan(original, Path('/new/payload.usd'))
    assert original == before and smoke['num_envs'] == 512 and smoke['seed'] == 212
    assert smoke['task'] == original['training_task'] and smoke['seconds'] == 30
    assert sum(c['num_envs'] for c in formal) == 48
    for a, b in zip(original['cases'], formal, strict=True):
        assert {k:v for k,v in a.items() if k != 'overrides'} == {
            k:v for k,v in b.items() if k != 'overrides'}
        asset_key = 'env.scene.robot.spawn.usd_path='
        assert [s for s in a['overrides'] if not s.startswith(asset_key)] == [
            s for s in b['overrides'] if not s.startswith(asset_key)]
    for case, noise in [(smoke, False), *[(c, True) for c in formal]]:
        cmd = evaluation_command('python', case, 'model.pt', 'report.json', noise=noise)
        assert cmd[3] == 'tools.evaluate_policy'
        assert ('--observation-noise' in cmd) is noise
        assert cmd[cmd.index('--num-envs')+1] == str(case['num_envs'])
        assert all('tools.train' not in token for token in cmd)


def test_repair_rejects_changed_formal_counts_seeds_or_training_focus():
    for field, value in [('num_envs', 512), ('seed', 3601), ('seconds', 20)]:
        original = original_fixture()
        original['cases'][0][field] = value
        with pytest.raises(ValueError):
            repair_plan(original, Path('new.usd'))
    original = original_fixture()
    original['cases'][0]['overrides'].append('env.upper_gyro_lag_half_focus=True')
    with pytest.raises(ValueError, match='focus OFF'):
        repair_plan(original, Path('new.usd'))


def test_error_checkpoint_archive_retention_is_explicit_hashed_in_scope_and_not_promotion(tmp_path):
    run = tmp_path/'run'
    run.mkdir()
    p = run/'model_23370.pt'
    p.write_bytes(b'only unit-test bytes')
    manifest = dict(status='error', candidate=None)
    assert extra_checkpoint(run, manifest) is None
    assert extra_checkpoint(run, manifest, p, sha(p)) == p.resolve()
    assert manifest == dict(status='error', candidate=None)
    for m, path, digest in [(manifest, p, None), (manifest, None, sha(p)),
            (manifest, p, 'bad'), (dict(status='training'), p, sha(p)),
            (dict(status='error', candidate=str(p)), p, sha(p)),
            (manifest, tmp_path/'model_23370.pt', sha(p))]:
        with pytest.raises(ValueError):
            extra_checkpoint(run, m, path, digest)
