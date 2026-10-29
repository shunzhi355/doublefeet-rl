"""Freeze an explicit no-policy planar-force adapter probe; never start PPO."""

import argparse
import json
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from tools.train_payload import sha
from tools.train_robustness import freeze_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--native-test-log', type=Path, required=True)
    args = parser.parse_args()
    if not args.name.replace('_', '').isalnum():
        parser.error('Safe explicit diagnostic name required')
    root = Path(__file__).resolve().parents[1]
    out = root/'outputs'/args.name
    assert not out.exists()
    tests = args.native_test_log.read_text()
    assert '1097 passed, 52 warnings' in tests and ' failed' not in tests and 'ERROR ' not in tests
    reference = root/'outputs/diag78r2_external_force_fdt_20261029'
    assert sha(reference/'independent_review.json') == (
        'c1162b1a27e27fc25e0a5de66fbce00b330edeb45a0872f9a5cf187e3745070e')
    old = json.loads((reference/'manifest.json').read_text())
    assert old['status'] == 'awaiting_analysis' and old['no_learning']
    source_usd = reference/'frozen/outputs/force_inputs/centered_full_box.usd'
    # Use the exact audited centered full-box asset, never search for another USD.
    expected_usd = '5c9333069beac0611df20ecf7e6b9db22b76991b102fff7a98eb67aa9d73aca0'
    assert sha(source_usd) == expected_usd
    out.mkdir()
    frozen, hashes, environment = freeze_source(root, out)
    usd = frozen/'outputs/force_probe_input.usd'
    usd.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_usd, usd)
    shutil.copy2(args.native_test_log, out/'native_tests.log')
    shutil.copy2(reference/'independent_review.json', out/'force78r2_review.json')
    runtime = out/'runtime_sources'
    runtime.mkdir()
    site = Path(sysconfig.get_path('purelib'))
    runtime_files = {
        'isaaclab_wrench_composer.py': 'isaaclab/source/isaaclab/isaaclab/utils/wrench_composer.py',
        'newton_articulation.py': 'isaaclab_newton/assets/articulation/articulation.py',
        'newton_articulation_data.py': 'isaaclab_newton/assets/articulation/articulation_data.py',
        'newton_shared_kernels.py': 'isaaclab_newton/assets/kernels.py',
        'newton_manager.py': 'isaaclab_newton/physics/newton_manager.py',
        'manager_based_rl_env.py': 'isaaclab/source/isaaclab/isaaclab/envs/manager_based_rl_env.py',
    }
    for name, relative in runtime_files.items():
        shutil.copy2(site/relative, runtime/name)
    command = [sys.executable, '-u', '-m', 'tools.probe_external_wrench', '--pulse-controller',
               '--usd', str(usd), '--usd-sha256', expected_usd, '--output', str(out/'probe.json')]
    m = dict(status='running', no_learning=True, no_policy_loaded=True,
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        source_hashes=hashes, native_tests_sha256=sha(out/'native_tests.log'),
        runtime_source_hashes={p.name:sha(p) for p in sorted(runtime.glob('*.py'))},
        prior_force78r2_review_sha256=sha(out/'force78r2_review.json'),
        usd_sha256=expected_usd, command=command, accepted=False, hardware_qualified=False,
        recovery_enabled=False, independent3600_unconsumed=True,
        scope='Free-flight force scheduler/physics/reset adapter only; no walking or training proof.')

    def save():
        (out/'manifest.json').write_text(json.dumps(m, indent=2, allow_nan=False)+'\n')

    save()
    try:
        with (out/'probe.log').open('x') as log:
            subprocess.run(command, cwd=frozen, env=environment, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        p = json.loads((out/'probe.json').read_text())
        assert p['accepted_preflight'] and p['pulse_controller']
        assert p['reset_cancellation_audit']['reset_calls'] == 1
        m.update(status='awaiting_analysis', report_sha256=sha(out/'probe.json'),
                 raw_trace=p['raw_trace'])
    except Exception as exc:
        m.update(status='error', error=repr(exc))
        raise
    finally:
        save()
        print(json.dumps(dict(status=m['status'], run=str(out))), flush=True)


if __name__ == '__main__':
    main()
