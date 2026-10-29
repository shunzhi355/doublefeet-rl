"""Preflight/review-gated600-update208-critic continuation from the retained68 model."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

from doublefeet_rl.inertia_mixture import CASE_NAMES, METADATA_HASHES
from tools.diagnose_robustness import evaluation_command
from tools.refine_payload import assess
from tools.review_motion_scores import load_trace, recompute
from tools.train_distributed_payload import development_cases, setup
from tools.train_payload import sha
from tools.train_robustness import freeze_source

PARENT_SHA = '4bfd4c9f690a0ba0f518888817616ba43e5db592153b3786e379585933c0a5ed'
REVIEW76_SHA = '30de1c57112c2d4c4681453f3d3c3bc847247038a2ca8fa7e88944d333ef53fe'
REVIEW77_SHA = '3d2ca3da3cadcc10f2f4e9af03bcf66a166bca318c1e6971dd39556cd8a5ac51'
FORCE78_REVIEW_SHA = 'c1162b1a27e27fc25e0a5de66fbce00b330edeb45a0872f9a5cf187e3745070e'
REVIEW79_SHA = '496b85b1ff0702a095f55a37e6989035d4c5763f5b9d378b1fc23d47d8cd0e41'
LONG_TASKS = {
    'DoubleFeet-MemoryCommandWalk-v5': 'DoubleFeet-LongMemoryCommandWalk-v15',
    'DoubleFeet-MemoryRobustWalk-v5': 'DoubleFeet-LongMemoryRobustWalk-v15',
    'DoubleFeet-MemoryLineFollow-v5': 'DoubleFeet-LongMemoryLineFollow-v15',
    'DoubleFeet-MemoryRobustLineFollow-v5': 'DoubleFeet-LongMemoryRobustLineFollow-v15',
}
LINE_SETTINGS = {
    'env.scene.line_camera.update_period': '0.0',
    'env.scene.ahrs_reference.update_period': '0.0',
    'env.commands.base_velocity.pursuit_body_yaw_compensation': 'True',
    'env.commands.base_velocity.pursuit_body_filter_s': '1.0',
    'env.commands.base_velocity.pursuit_body_filter_limit': '0.03',
    'env.commands.base_velocity.visual_integral': 'True',
    'env.commands.base_velocity.visual_integral_gain': '0.01',
    'env.commands.base_velocity.visual_integral_limit': '0.015',
    'env.commands.base_velocity.visual_error_filter_s': '1.0',
    'env.commands.base_velocity.pursuit_target_roi': '1',
}


def evaluation_cases(assets, long_history=False):
    basic, extended = development_cases(assets)
    for case in [*basic, *extended]:
        if long_history:
            case['task'] = LONG_TASKS[case['task']]
        if 'LineFollow' in case['task']:
            settings = dict(s.split('=', 1) for s in case['overrides']) | LINE_SETTINGS
            case['overrides'] = [k+'='+v for k, v in settings.items()]
    assert sum(c['num_envs'] for c in [*basic, *extended]) == 192
    assert sum(c['num_envs'] for c in [*basic, *extended] if 'LineFollow' in c['task']) == 32
    return basic, extended


def validate_preflight_review(out, review_path, review_digest, manifest):
    """Require a review of this exact immutable preflight, before any optimizer work."""
    assert manifest['status'] == 'awaiting_preflight_review'
    assert review_path.resolve() == (out/'preflight_review.json').resolve()
    assert sha(review_path) == review_digest
    assert sha(out/'manifest.json') == sha(out/'preflight_manifest.json')
    proof = json.loads(review_path.read_text())
    assert proof['accepted_preflight'] and proof['no_optimizer_update']
    assert proof['preflight_manifest_sha256'] == sha(out/'preflight_manifest.json')
    assert proof['critic_inputs_raw512x200_recomputed']
    assert proof['all512_worlds11_bodies3_backends_properties_recomputed']
    for filename, key in (('probe_privileged.json', 'privileged_probe_sha256'),
                          ('probe_payload.json', 'payload_probe_sha256')):
        assert sha(out/filename) == manifest[key]
    if manifest.get('long_history'):
        for key in ('actor_history50_hashes_all201_verified',
                    'old_actor270_on_same_latest5_outputs_verified', 'export2700_checked'):
            assert proof[key]
        assert sha(out/'parent_export/manifest.json') == manifest['parent_export_sha256']
    if manifest.get('actor_variance_seed'):
        assert proof['new_actor_variance_seed_independently_recomputed']
    return proof


def validate_terminal_checkpoint(parent, candidate, actor_dimension=270):
    """Check the retained terminal update, including every populated Adam counter."""
    import torch

    from doublefeet_rl.command_scaling import _validate_mlp

    assert actor_dimension in (270, 2700)
    _validate_mlp(parent['actor_state_dict'], actor_dimension, 10, True)
    _validate_mlp(candidate['actor_state_dict'], actor_dimension, 10, True)
    _validate_mlp(candidate['critic_state_dict'], 208, 1, False)
    assert candidate['iter'] - parent['iter'] == 599
    for key in ('actor_state_dict', 'critic_state_dict'):
        assert all(torch.isfinite(v).all() for v in candidate[key].values())
    assert torch.equal(candidate['actor_state_dict']['distribution.std_param'],
                       torch.full((10,), .04))
    old, new = parent['optimizer_state_dict'], candidate['optimizer_state_dict']
    assert old['param_groups'] == new['param_groups']
    assert all(group['lr'] == 1.5e-5 for group in new['param_groups'])
    assert old['state'].keys() == new['state'].keys() and len(new['state']) == 16
    steps = {}
    for key, state in new['state'].items():
        assert state.keys() == old['state'][key].keys()
        assert all(torch.isfinite(value).all() for value in state.values())
        steps[str(key)] = float(state['step'] - old['state'][key]['step'])
        assert steps[str(key)] == 12000
    assert candidate['critic_state_dict']['mlp.0.weight'][:, 47:].abs().max() > 0
    if actor_dimension == 2700:
        from doublefeet_rl.long_history import SHORT_COLUMNS

        extra = sorted(set(range(2700))-set(SHORT_COLUMNS))
        assert candidate['actor_state_dict']['mlp.0.weight'][:, extra].abs().max() > 0
    return dict(iteration_increment=599, adam_step_increments=steps,
                actor_dimension=actor_dimension, critic_dimension=208, finite_parameters=True,
                stored_std=.04, learning_rate=1.5e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--native-test-log', type=Path)
    parser.add_argument('--continue-reviewed', type=Path)
    parser.add_argument('--review-sha256')
    parser.add_argument('--long-history', action='store_true')
    parser.add_argument('--actor-variance-seed', action='store_true')
    args = parser.parse_args()
    if args.actor_variance_seed and not args.long_history:
        parser.error('Actor variance seeding requires the explicit long-history contract')
    if not args.name.replace('_', '').isalnum():
        parser.error('Safe explicit run name required')
    root = Path(__file__).resolve().parents[1]
    out = root/'outputs'/args.name
    assert not (root/'outputs/robust_holdout_3600_claim.json').exists()
    if bool(args.continue_reviewed) != bool(args.review_sha256):
        parser.error('Continuation requires the explicit independent review and digest')
    if args.continue_reviewed:
        assert args.native_test_log is None and out.is_dir()
        m = json.loads((out/'manifest.json').read_text())
        assert args.long_history == m.get('long_history', False)
        assert args.actor_variance_seed == m.get('actor_variance_seed', False)
        validate_preflight_review(out, args.continue_reviewed, args.review_sha256, m)
        frozen = out/'frozen'
        environment = dict(os.environ, PYTHONPATH=str(frozen/'src')+os.pathsep+str(frozen))
        m['preflight_review_sha256'] = args.review_sha256
    else:
        import torch

        from tools.cycle_critic_checkpoint import expand_privileged_checkpoint

        expand = expand_privileged_checkpoint
        extra_receipts = []
        if args.long_history:
            from tools.long_history_checkpoint import expand_long_history_checkpoint

            expand = partial(expand_long_history_checkpoint,
                             actor_variance_seed=args.actor_variance_seed)
            previous = root/'outputs/robust77_privileged208_yaw_20261029'
            force = root/'outputs/diag78r2_external_force_fdt_20261029'
            assert sha(previous/'independent_review.json') == REVIEW77_SHA
            assert sha(force/'independent_review.json') == FORCE78_REVIEW_SHA
            completed77 = json.loads((previous/'independent_review.json').read_text())
            completed78 = json.loads((force/'independent_review.json').read_text())
            assert completed77['passed'] == 171 and completed77['attempts'] == 192
            assert completed77['all208_raw_metric_records_recomputed']
            assert completed78['accepted_preflight'] and completed78['no_learning']
            for base, receipt in ((previous, completed77), (force, completed78)):
                assert sha(base/'manifest.json') == receipt['manifest_sha256']
                extra_receipts.append((base/'independent_review.json',
                                       'complete77_review.json' if base == previous
                                       else 'force78r2_review.json'))
            if args.actor_variance_seed:
                failed_long = root/'outputs/robust79_long_history50_20261029'
                assert sha(failed_long/'independent_review.json') == REVIEW79_SHA
                failed_review = json.loads((failed_long/'independent_review.json').read_text())
                assert failed_review['attempts'] == 192 and failed_review['passed'] == 0
                assert failed_review['actor_dimension'] == 2700
                assert failed_review['all208_raw_metric_records_recomputed']
                assert sha(failed_long/'manifest.json') == failed_review['manifest_sha256']
                extra_receipts.append((failed_long/'independent_review.json',
                                       'complete79_review.json'))
        assert args.native_test_log is not None and not out.exists()
        tests = args.native_test_log.read_text()
        assert ' passed' in tests and ' failed' not in tests and 'ERROR ' not in tests
        old_dir = root/'outputs/diag76_middle_roi_controller68_line_matrix_20261029'
        assert sha(old_dir/'independent_review.json') == REVIEW76_SHA
        old = json.loads((old_dir/'manifest.json').read_text())
        review = json.loads((old_dir/'independent_review.json').read_text())
        assert review['passed'] == 27 and review['attempts'] == review['survivors'] == 32
        assert review['decoded_images'] == 12000 and review['controller_samples_replayed'] == 240000
        assert sha(old_dir/'manifest.json') == review['manifest_sha256']
        assert sha(old['candidate']) == old['candidate_sha256'] == PARENT_SHA
        parent68 = root/'outputs/robust68_cycle_lateral_drift_weight1_20261029'
        assert sha(parent68/'independent_review.json') == (
            'b23b5fbeeed1f8fd6d262bb85b5e1118f3aa797312fa4725313104f703b42250')
        assert sha(parent68/'manifest.json') == (
            'b4f4138ad2f5f8501bc6f931fdb03c13b9a714e13c94c114956403c062eb7d34')
        out.mkdir(exist_ok=False)
        frozen, hashes, environment = freeze_source(root, out)
        assets = frozen/'outputs/payload63_estimates'
        assets.mkdir(parents=True)
        for name, digest in zip(CASE_NAMES, METADATA_HASHES, strict=True):
            source = old_dir/'frozen/outputs/payload63_estimates'/(name+'.json')
            assert sha(source) == digest
            metadata = json.loads(source.read_text())
            assert sha(source.with_suffix('.usd')) == metadata['payload_sha256']
            for path in (source, source.with_suffix('.usd')):
                shutil.copy2(path, assets/path.name)
        inputs = frozen/'outputs/robust_inputs'
        inputs.mkdir(parents=True, exist_ok=True)
        source = inputs/'parent68_critic47.pt'
        resume = inputs/('parent68_actor2700_critic208.pt' if args.long_history
                         else 'parent68_critic208.pt')
        if args.actor_variance_seed:
            resume = inputs/'parent68_actor2700_critic208_variance_seed.pt'
        shutil.copy2(old['candidate'], source)
        torch.save(expand(
            torch.load(source, map_location='cpu', weights_only=False)), resume)
        for source_path, filename in ((args.native_test_log, 'native_tests.log'),
            (old_dir/'independent_review.json', 'complete76_review.json'),
            (old_dir/'manifest.json', 'reference76_manifest.json'),
            (parent68/'independent_review.json', 'complete68_review.json'), *extra_receipts):
            shutil.copy2(source_path, out/filename)
        usd = assets/'centered_full_box.usd'
        seed, settings = setup(usd)
        settings += ['env.events.payload_distribution.params.metadata_directory='+str(assets),
                     'env.rewards.cycle_lateral_drift.weight=-1.0']
        basic, extended = evaluation_cases(assets, long_history=args.long_history)
        actor_dimension = 2700 if args.long_history else 270
        training_task = ('DoubleFeet-LongMemoryPrivilegedWalk-v15' if args.long_history
                         else 'DoubleFeet-PrivilegedMemoryWalk-v14')
        m = dict(status='preflight', source_commit=subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(), source_hashes=hashes,
            source_resume_checkpoint=str(source), source_resume_sha256=PARENT_SHA,
            resume_checkpoint=str(resume), resume_sha256=sha(resume),
            training_task=training_task, training_seed=seed,
            training_num_envs=512, iterations=600, rollout_steps=48,
            actor_dimension=actor_dimension, long_history=args.long_history,
            actor_variance_seed=args.actor_variance_seed,
            training_critic_dimension=208, cycle_lateral_drift_weight=-1.,
            training_overrides=settings, cases=basic, extended_cases=extended, results=[],
            parent76_review_sha256=REVIEW76_SHA, native_tests_sha256=sha(out/'native_tests.log'),
            accepted=False, hardware_qualified=False, recovery_enabled=False,
            independent3600_unconsumed=True,
            scope='Terminal600-update continuation from68 with training-only208 critic. '
                  'Same reward/domain ranges; frozen76 controller only in32 line evaluations. '
                  'All160 fixed-command starts and original numeric gates retained. '
                  'Full208 value/Adam retained; actor contract is declared explicitly. '
                  'More updates and wider-network RNG draws are not a paired causal ablation.')
        if args.long_history:
            m.update(history_samples=50, previous77_review_sha256=REVIEW77_SHA,
                force78r2_review_sha256=FORCE78_REVIEW_SHA,
                observation_contract='v15_long_history50_2700',
                scope=m['scope']+' New2700 actor requires50 causal samples per existing term. '
                    'No new sensor/latent-domain actor input. Force78 is API proof only; '
                    'this controlled history trial keeps original velocity impulses.')
        if args.actor_variance_seed:
            m.update(previous79_review_sha256=REVIEW79_SHA,
                scope=m['scope']+' Only new actor Adam variances use a same-feature max5 prior. '
                    'All original parameters/moments/counters/groups remain unchanged. '
                    'Seeded values are heuristic priors, not measured new-coordinate history.')

    def save():
        (out/'manifest.json').write_text(json.dumps(m, indent=2, allow_nan=False)+'\n')

    def run(name, command):
        m.update(current_job=name, current_command=command)
        save()
        with (out/(name+'.log')).open('x') as log:
            subprocess.run(command, cwd=frozen, env=environment,
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    def evaluate(phase, checkpoint, cases):
        for case in cases:
            name = phase+'_'+case['name']
            rp, mp = out/(name+'.json'), out/(name+'_motion.npz')
            run(name, evaluation_command(sys.executable, case, checkpoint, rp)
                + ['--initial-state-audit', '--motion-trace', str(mp)])
            report = json.loads(rp.read_text())
            result = assess(case, report, checkpoint)
            rows, error = recompute(case, report, load_trace(mp, report))
            result.update(name=name, report_sha256=sha(rp), motion_sha256=sha(mp),
                          per_environment_raw_recomputation=rows, maximum_metric_error=error)
            m['results'].append(result)
            save()

    save()
    try:
        resume = Path(m['resume_checkpoint'])
        assert sha(resume) == m['resume_sha256']
        assert sha(m['source_resume_checkpoint']) == PARENT_SHA
        assert all(sha(frozen/p) == h for p, h in m['source_hashes'].items())
        settings = m['training_overrides']
        if not args.continue_reviewed:
            run('probe_privileged', [sys.executable, '-u', '-m', 'tools.probe_privileged_critic',
                '--source-checkpoint', m['source_resume_checkpoint'], '--source-sha256', PARENT_SHA,
                '--checkpoint', str(resume), '--checkpoint-sha256', m['resume_sha256'],
                '--output', str(out/'probe_privileged.json'),
                *(['--long-history'] if args.long_history else []),
                *(['--actor-variance-seed'] if args.actor_variance_seed else []),
                *[arg for item in settings for arg in ('--override', item)]])
            p = json.loads((out/'probe_privileged.json').read_text())
            assert p['accepted_preflight'] and p['no_optimizer_update']
            m['privileged_probe_sha256'] = sha(out/'probe_privileged.json')
            if args.long_history:
                assert p['actor_dimension'] == 2700
                assert p['all201x512x2700_host_packing_bitwise_equal']
                run('export_parent', [sys.executable, '-u', '-m', 'tools.export_actor_checked',
                    '--checkpoint', str(resume), '--checkpoint-sha256', m['resume_sha256'],
                    '--contract', 'v15_long_history50_2700', '--output', str(out/'parent_export')])
                exported = json.loads((out/'parent_export/manifest.json').read_text())
                assert exported['numeric_export_verified'] and exported['samples'] == 513
                assert exported['input']['shape'] == [1, 2700]
                m['parent_export_sha256'] = sha(out/'parent_export/manifest.json')
            assets = frozen/'outputs/payload63_estimates'
            usd = assets/'centered_full_box.usd'
            run('probe_payload', [sys.executable, '-u', '-m', 'tools.probe_robustness',
                '--task', m['training_task'], '--num-envs', '512', '--nominal-fraction', '.25',
                '--mu-range', '.65', '1.1', '--mu-split', '.8', '--mu-endpoint-focus',
                '--upper-mu-lag-focus', '--endpoint-lag-rehearsal', '--upper-gyro-lag-focus',
                '--usd', str(usd), '--usd-sha256', sha(usd),
                '--payload-metadata', str(usd.with_suffix('.json')),
                '--metadata-sha256', sha(usd.with_suffix('.json')),
                '--distribution-metadata-directory', str(assets),
                '--output', str(out/'probe_payload.json')])
            p = json.loads((out/'probe_payload.json').read_text())
            assert p['accepted_preflight']
            assert p['payload_runtime']['all_full_tensors_and_com_verified']
            assert p['critic_shape'] == [512, 208]
            assert p['actor_shape'] == [512, m['actor_dimension']]
            m['payload_probe_sha256'] = sha(out/'probe_payload.json')
            evaluate('before', resume, m['cases'][:1])
            m['status'] = 'awaiting_preflight_review'
            save()
            shutil.copy2(out/'manifest.json', out/'preflight_manifest.json')
            print(json.dumps(dict(status=m['status'], run=str(out))), flush=True)
            return
        m['status'] = 'training'
        run('train', [sys.executable, '-u', '-m', 'tools.train_iteration',
            '--task', m['training_task'], '--name', args.name, '--iterations', '600',
            '--num-envs', '512', '--eval-num-envs', '512', '--seed', str(m['training_seed']),
            '--checkpoint', str(resume),
            *[arg for item in settings for arg in ('--override', item)]])
        inner = json.loads((frozen/'outputs/iterations'/args.name/'manifest.json').read_text())
        candidate = Path(inner['checkpoint'])
        import torch

        checkpoint_proof = validate_terminal_checkpoint(
            torch.load(resume, map_location='cpu', weights_only=False),
            torch.load(candidate, map_location='cpu', weights_only=False),
            actor_dimension=m['actor_dimension'])
        m.update(status='evaluating', candidate=str(candidate), candidate_sha256=sha(candidate),
                 terminal_checkpoint_audit=checkpoint_proof)
        save()
        evaluate('after', candidate, m['cases'])
        evaluate('after_extended', candidate, m['extended_cases'])
        assert all(sha(frozen/p) == h for p, h in m['source_hashes'].items())
        assert sha(resume) == m['resume_sha256']
        assert not (root/'outputs/robust_holdout_3600_claim.json').exists()
        m['status'] = 'awaiting_analysis'
        save()
        print(json.dumps(dict(status=m['status'], candidate_sha256=m['candidate_sha256'])),
              flush=True)
    except Exception as exc:
        m.update(status='error', error=repr(exc))
        save()
        raise


if __name__ == '__main__':
    main()
