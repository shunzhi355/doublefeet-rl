"""Eight paired no-learning ground-contact force cases from retained68; never PPO."""

import argparse
import json
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from tools.audit_feedback_timing import compare_initial
from tools.contact_force_cases import contact_force_cases
from tools.diagnose_robustness import evaluation_command
from tools.refine_payload import assess
from tools.review_motion_scores import load_trace, recompute
from tools.train_payload import sha
from tools.train_robustness import freeze_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--native-test-log', type=Path, required=True)
    args = parser.parse_args()
    if not args.name.replace('_', '').isalnum():
        parser.error('Fresh safe diagnostic name required')
    root = Path(__file__).resolve().parents[1]
    out = root/'outputs'/args.name
    assert not out.exists()
    tests = args.native_test_log.read_text()
    assert '1100 passed, 52 warnings' in tests and ' failed' not in tests and 'ERROR ' not in tests
    reference = root/'outputs/robust68_cycle_lateral_drift_weight1_20261029'
    force80 = root/'outputs/diag80_planar_pulse_native_reset_20261029'
    assert sha(reference/'manifest.json') == 'b4f4138ad2f5f8501bc6f931fdb03c13b9a714e13c94c114956403c062eb7d34'
    assert sha(reference/'independent_review.json') == 'b23b5fbeeed1f8fd6d262bb85b5e1118f3aa797312fa4725313104f703b42250'
    assert sha(force80/'independent_review.json') == 'bc10cfdbb8d533b4c4b7bf315a38394b5cda2f50b2f5c1c39148df497bb02619'
    parent = json.loads((reference/'manifest.json').read_text())
    proof80 = json.loads((force80/'independent_review.json').read_text())
    assert sha(force80/'manifest.json') == proof80['manifest_sha256']
    assert proof80['accepted_preflight'] and proof80['selected_reset_cancellation_replayed']
    assert proof80['all175_pulse_ledger_rows_replayed'] and proof80['no_learning']
    parent_sha = '4bfd4c9f690a0ba0f518888817616ba43e5db592153b3786e379585933c0a5ed'
    assert sha(parent['candidate']) == parent_sha
    out.mkdir()
    frozen, hashes, environment = freeze_source(root, out)
    for name in ('force_pulse.py', 'force_hook.py'):
        assert sha(frozen/'src/doublefeet_rl'/name) == sha(force80/'frozen/src/doublefeet_rl'/name)
    inputs = frozen/'outputs/contact_force_inputs'
    inputs.mkdir()
    checkpoint = inputs/'parent68_actor270_critic47.pt'
    shutil.copy2(parent['candidate'], checkpoint)
    asset = inputs/'centered_full_box.usd'
    source_usd = force80/'frozen/outputs/force_probe_input.usd'
    assert sha(source_usd) == '5c9333069beac0611df20ecf7e6b9db22b76991b102fff7a98eb67aa9d73aca0'
    shutil.copy2(source_usd, asset)
    shutil.copy2(args.native_test_log, out/'native_tests.log')
    shutil.copy2(force80/'independent_review.json', out/'force80_review.json')
    shutil.copy2(reference/'independent_review.json', out/'parent68_review.json')
    runtime = out/'runtime_sources'
    runtime.mkdir()
    site = Path(sysconfig.get_path('purelib'))
    paths = {
        'isaaclab_wrench_composer.py': 'isaaclab/source/isaaclab/isaaclab/utils/wrench_composer.py',
        'newton_articulation.py': 'isaaclab_newton/assets/articulation/articulation.py',
        'newton_articulation_data.py': 'isaaclab_newton/assets/articulation/articulation_data.py',
        'newton_shared_kernels.py': 'isaaclab_newton/assets/kernels.py',
        'newton_manager.py': 'isaaclab_newton/physics/newton_manager.py',
        'manager_based_rl_env.py': 'isaaclab/source/isaaclab/isaaclab/envs/manager_based_rl_env.py',
    }
    for name, relative in paths.items():
        assert sha(site/relative) == proof80['runtime_source_hashes'][name]
        shutil.copy2(site/relative, runtime/name)
    cases = contact_force_cases(inputs)
    m = dict(status='evaluating', no_learning=True, source_hashes=hashes,
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        parent_sha256=parent_sha, checkpoint=str(checkpoint), usd_sha256=sha(asset),
        cases=cases, results=[], pairings={}, native_tests_sha256=sha(out/'native_tests.log'),
        force80_review_sha256=sha(out/'force80_review.json'),
        runtime_source_hashes=proof80['runtime_source_hashes'], accepted=False,
        hardware_qualified=False, recovery_enabled=False, independent3600_unconsumed=True,
        scope='64 exposed starts per OFF/ON member; original30s walk gates, full-box estimate only. '
              'No learning, new policy, held-out qualification or get-up. Complete physical/source '
              'evidence is required before proposing real-force training.')

    def save():
        (out/'manifest.json').write_text(json.dumps(m, indent=2, allow_nan=False)+'\n')

    save()
    try:
        for case in cases:
            name = case['name']
            report_path, motion_path = out/(name+'.json'), out/(name+'_motion.npz')
            force_path = out/(name+'_force.npz')
            command = evaluation_command(sys.executable, case, checkpoint, report_path)+[
                '--initial-state-audit', '--motion-trace', str(motion_path),
                '--contact-force-mode', case['mode'], '--contact-force-trace', str(force_path)]
            m.update(current_job=name, current_command=command)
            save()
            with (out/(name+'.log')).open('x') as log:
                subprocess.run(command, cwd=frozen, env=environment, check=True,
                               stdout=log, stderr=subprocess.STDOUT)
            report = json.loads(report_path.read_text())
            result = assess(case, report, checkpoint)
            rows, error = recompute(case, report, load_trace(motion_path, report))
            receipt = report['contact_force_diagnostic']
            assert receipt['mode'] == case['mode'] and receipt['status'] == 'completed'
            assert receipt['all_arrays_finite'] and sha(force_path) == receipt['sha256']
            m['results'].append(result | dict(report_sha256=sha(report_path),
                motion_sha256=sha(motion_path), force_sha256=sha(force_path),
                per_environment_raw_recomputation=rows, maximum_metric_error=error))
            if case['mode'] == 'on':
                off = json.loads((out/f"force_off_seed{case['seed']}.json").read_text())
                pairing = compare_initial(off, report, {})
                assert all(pairing.values()), pairing
                m['pairings'][str(case['seed'])] = pairing
            save()
        m['status'] = 'awaiting_analysis'
    except Exception as exc:
        m.update(status='error', error=repr(exc))
        raise
    finally:
        save()
        print(json.dumps(dict(status=m['status'], results=[{k:r[k] for k in (
            'name', 'passed', 'attempts', 'survivors')} for r in m['results']])), flush=True)


if __name__ == '__main__':
    main()
