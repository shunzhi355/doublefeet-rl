"""Preflight/review-gated600-update208-critic continuation from the retained68 model."""

import argparse
import json
import os
import shutil
import subprocess
import sys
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


def evaluation_cases(assets):
    basic, extended = development_cases(assets)
    for case in [*basic, *extended]:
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
    return proof


def validate_terminal_checkpoint(parent, candidate):
    """Check the retained terminal update, including every populated Adam counter."""
    import torch

    from doublefeet_rl.command_scaling import _validate_mlp

    _validate_mlp(candidate['actor_state_dict'], 270, 10, True)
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
    return dict(iteration_increment=599, adam_step_increments=steps,
                actor_dimension=270, critic_dimension=208, finite_parameters=True,
                stored_std=.04, learning_rate=1.5e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--native-test-log', type=Path)
    parser.add_argument('--continue-reviewed', type=Path)
    parser.add_argument('--review-sha256')
    args = parser.parse_args()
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
        validate_preflight_review(out, args.continue_reviewed, args.review_sha256, m)
        frozen = out/'frozen'
        environment = dict(os.environ, PYTHONPATH=str(frozen/'src')+os.pathsep+str(frozen))
        m['preflight_review_sha256'] = args.review_sha256
    else:
        import torch

        from tools.cycle_critic_checkpoint import expand_privileged_checkpoint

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
        resume = inputs/'parent68_critic208.pt'
        shutil.copy2(old['candidate'], source)
        torch.save(expand_privileged_checkpoint(
            torch.load(source, map_location='cpu', weights_only=False)), resume)
        for source_path, filename in ((args.native_test_log, 'native_tests.log'),
            (old_dir/'independent_review.json', 'complete76_review.json'),
            (old_dir/'manifest.json', 'reference76_manifest.json'),
            (parent68/'independent_review.json', 'complete68_review.json')):
            shutil.copy2(source_path, out/filename)
        usd = assets/'centered_full_box.usd'
        seed, settings = setup(usd)
        settings += ['env.events.payload_distribution.params.metadata_directory='+str(assets),
                     'env.rewards.cycle_lateral_drift.weight=-1.0']
        basic, extended = evaluation_cases(assets)
        m = dict(status='preflight', source_commit=subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(), source_hashes=hashes,
            source_resume_checkpoint=str(source), source_resume_sha256=PARENT_SHA,
            resume_checkpoint=str(resume), resume_sha256=sha(resume),
            training_task='DoubleFeet-PrivilegedMemoryWalk-v14', training_seed=seed,
            training_num_envs=512, iterations=600, rollout_steps=48,
            actor_dimension=270, training_critic_dimension=208, cycle_lateral_drift_weight=-1.,
            training_overrides=settings, cases=basic, extended_cases=extended, results=[],
            parent76_review_sha256=REVIEW76_SHA, native_tests_sha256=sha(out/'native_tests.log'),
            accepted=False, hardware_qualified=False, recovery_enabled=False,
            independent3600_unconsumed=True,
            scope='Terminal600-update continuation from68 with training-only208 critic. '
                  'Same reward/domain ranges; frozen76 controller only in32 line evaluations. '
                  'All160 fixed-command starts and original numeric gates retained. '
                  'Full208 value/Adam retained, actor270 deploy contract unchanged. '
                  'More updates and wider-network RNG draws are not a paired causal ablation.')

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
                *[arg for item in settings for arg in ('--override', item)]])
            p = json.loads((out/'probe_privileged.json').read_text())
            assert p['accepted_preflight'] and p['no_optimizer_update']
            m['privileged_probe_sha256'] = sha(out/'probe_privileged.json')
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
            torch.load(candidate, map_location='cpu', weights_only=False))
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
