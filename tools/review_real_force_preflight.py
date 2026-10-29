"""File-only512x6000 force/ledger and three-backend payload replay before PPO."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from doublefeet_rl.inertia_mixture import load_specs
from doublefeet_rl.payload_inertia import tensor_from_principal
from tools.learning_rate_checks import assert_exact_tree
from tools.refine_payload import assess
from tools.review_motion_scores import load_trace, recompute
from tools.train_payload import sha


def review(run):
    run = Path(run)
    m = json.loads((run/'manifest.json').read_text())
    assert m['status'] == 'awaiting_preflight_review'
    assert sha(run/'manifest.json') == sha(run/'preflight_manifest.json')
    assert all(sha(run/'frozen'/name) == digest for name,digest in m['source_hashes'].items())
    anchored = m.get('parent_anchor_enabled',False)
    expected_tests = 1115 if anchored else 1106
    assert m['native_tests_passed']==expected_tests
    test_log = (run/'native_tests.log').read_text()
    assert str(expected_tests)+' passed' in test_log and ' failed' not in test_log
    assert 'ERROR ' not in test_log
    p = json.loads((run/'probe_force.json').read_text())
    assert p['accepted_preflight'] and p['no_learning'] and p['no_optimizer_update']
    weight=m['uniform_yaw_weight']
    assert weight in (-.5,0.) and p['uniform_yaw_weight']==weight
    assert (p['existing_yaw_weight'],p['existing_yaw_tolerance'],
            p['existing_support_fraction'])==(-5.,.06,.1)
    assert m['training_overrides'].count('env.rewards.normalized_body_yaw.weight='+str(weight))==1
    assert (p['actor_dimension'],p['critic_dimension'],p['policy_ticks'],p['physics_ticks']) == (
        270,47,600,6000)
    assert sha(run/'probe_force.json') == m['probe_sha256']
    assert p['all_original_weights_and_optimizer_states_exact']
    checkpoint = torch.load(m['checkpoint'],map_location='cpu',weights_only=False)
    if anchored:
        from tools.parent_anchor_checks import verify_parent_anchor

        assert m['training_task']==p['training_task']=='DoubleFeet-ParentAnchoredRealForceWalk-v17'
        verify_parent_anchor(p['parent_anchor_before'],checkpoint,0)
        verify_parent_anchor(p['parent_anchor_after'],checkpoint,0)
        assert weight==0.
    for name in ('loaded_before.pt','loaded_after.pt'):
        actual = torch.load(run/name,map_location='cpu',weights_only=False)
        assert set(actual) == {'actor_state_dict','critic_state_dict','optimizer_state_dict'}
        for key in actual:
            assert_exact_tree(checkpoint[key],actual[key])
    assert sha(m['checkpoint']) == m['parent_sha256'] == p['checkpoint_sha256']
    assert all('push_robot' not in names for names in p['registered_event_terms'].values())
    assert 'real_force' in p['registered_event_terms']['interval']
    assert sha(run/'probe_force.npz') == p['raw_trace']['sha256']
    with np.load(run/'probe_force.npz',allow_pickle=False) as stream:
        raw = {key:stream[key] for key in stream.files}
    assert all(np.isfinite(value).all() for value in raw.values())
    np.testing.assert_array_equal(raw['clock'],p['start_counter']+np.arange(1,6001))
    assert raw['requested_force'].shape == raw['bound_force'].shape == (6000,512,3)
    nominal = np.asarray(p['nominal'],dtype=bool)
    assert nominal.shape == (512,) and nominal.sum() == 128
    events, resets = {}, {}
    for event in p['events']:
        events.setdefault(event['counter'],[]).append(event)
        assert event['first_physics_counter'] == event['counter']+1
        assert event['counter'] >= p['start_counter']+2500
        assert event['duration_s'] == .1 and event['force_max_N'] == .5
        ids = np.asarray(event['env_ids'],dtype=int)
        assert len(ids) == len(np.unique(ids)) and np.all((0 <= ids)&(ids<512))
        amplitude,heading = np.asarray(event['amplitude_N']),np.asarray(event['heading_rad'])
        assert np.all((0 <= amplitude)&(amplitude <= .5))
        assert np.all((0 <= heading)&(heading <= 2*np.pi+1e-6))
        np.testing.assert_array_equal(event['nominal'],nominal[ids])
        target = np.stack((amplitude*np.cos(heading),amplitude*np.sin(heading),
                           np.zeros(len(ids))),-1)
        target[nominal[ids]] = 0
        np.testing.assert_allclose(event['force_N'],target,rtol=0,atol=1e-7)
    for reset in p['resets']:
        resets.setdefault(reset['counter'],[]).append(reset)
    force = np.zeros((512,3),dtype=np.float32)
    remaining, scheduled = np.zeros(512,dtype=np.int64),np.zeros(512,dtype=np.int64)
    ticks = np.zeros(512,dtype=np.int64)
    impulse = np.zeros((512,3),dtype=np.float64)
    for i,clock in enumerate(raw['clock']):
        for event in events.get(int(clock)-1,[]):
            ids = np.asarray(event['env_ids'],dtype=int)
            assert not remaining[ids].any()
            vectors = np.asarray(event['force_N'],dtype=np.float32)
            force[ids] = vectors
            active = np.any(vectors != 0,axis=-1)
            remaining[ids] = active*50
            scheduled[ids] += active
        expected = force*(remaining>0)[:,None]
        np.testing.assert_array_equal(raw['requested_force'][i],expected)
        remaining -= (remaining>0)
        np.testing.assert_array_equal(raw['remaining'][i],remaining)
        impulse += expected.astype(np.float64)*.002
        ticks += np.any(expected != 0,axis=-1)
        for reset in resets.get(int(clock),[]):
            ids = np.asarray(reset['env_ids'],dtype=int)
            np.testing.assert_array_equal(reset['remaining_before'],remaining[ids])
            force[ids],remaining[ids] = 0,0
    # The last post-policy interval call may schedule a pulse for tick6001.
    # Count that declaration, without inventing any force application after the trace.
    for event in events.get(int(raw['clock'][-1]),[]):
        ids = np.asarray(event['env_ids'],dtype=int)
        assert not remaining[ids].any()
        scheduled[ids] += np.any(np.asarray(event['force_N']) != 0,axis=-1)
    assert scheduled.sum() > 0 and ticks.sum() > 0
    assert not ticks[nominal].any() and not raw['requested_force'][:,nominal].any()
    np.testing.assert_allclose(raw['bound_force'],raw['requested_force'],rtol=0,atol=2e-6)
    for key in ('other_force_max','torque_max','post_wrench_max'):
        assert not raw[key].any(),key
    r = p['force_receipt']
    receipt_files = list((run/'frozen/outputs/force_preflight_receipts').glob('*.json'))
    assert len(receipt_files) == 1 and sha(receipt_files[0]) == p['force_receipt_sha256']
    assert json.loads(receipt_files[0].read_text()) == r
    assert (r['callback_cleanup_restored']
            and r['events'] == p['events'] and r['resets'] == p['resets'])
    np.testing.assert_array_equal(r['scheduled_pulses'],scheduled)
    np.testing.assert_array_equal(r['submitted_force_ticks'],ticks)
    np.testing.assert_allclose(r['submitted_impulse_N_s'],impulse,rtol=0,atol=1e-6)
    assert raw['yaw_error'].shape == raw['yaw_weighted_cost'].shape == (600,512)
    expected_yaw = weight*np.minimum((raw['yaw_error'].astype(np.float64)/.06)**2,25)
    # The native reward uses CUDA float32 division, including the manager's
    # multiply-by-dt/divide-by-dt. Replay those primitives independently of the
    # reward implementation and require exact equality, rather than comparing
    # CUDA reciprocal arithmetic to an arbitrarily tight float64 tolerance.
    assert raw['yaw_error'].dtype == raw['yaw_weighted_cost'].dtype == np.float32
    assert torch.cuda.is_available(), 'Native CUDA arithmetic replay required'
    with torch.inference_mode():
        error = torch.as_tensor(raw['yaw_error'],device='cuda')
        replay_yaw = torch.clamp(torch.square(error/.06),max=25.)*weight*.02/.02
        np.testing.assert_array_equal(raw['yaw_weighted_cost'],replay_yaw.cpu().numpy())
    assert raw['motor_effort'].shape == raw['motor_effort_limit'].shape == (600,512,10)
    assert np.all(np.abs(raw['motor_effort']) <= raw['motor_effort_limit']+1e-5)
    specs = load_specs(run/'frozen/outputs/payload63_estimates')
    ids = np.asarray(p['case_index'])
    assert np.bincount(ids,minlength=3).tolist() == [170,171,171]
    for phase in ('first_tick_properties','early_properties','final_properties'):
        for name,backends in p[phase]['bodies'].items():
            targets = [specs[i]['bodies_after'][name] for i in ids]
            com = np.asarray([b['com_m'] for b in targets])
            inertia = np.stack([tensor_from_principal(b['diagonal_inertia_kg_m2'],
                b['principal_axes_xyzw']) for b in targets])
            mass = np.asarray(backends['articulation']['mass'])
            target_mass = np.asarray([b['mass_kg'] for b in targets])
            if name == 'base_link':
                assert np.all(np.abs(mass-target_mass)<=.100001)
            else:
                np.testing.assert_allclose(mass,target_mass,rtol=1e-5,atol=1e-7)
            assert set(backends) == {'articulation','newton','mjwarp'}
            for values in backends.values():
                np.testing.assert_allclose(values['mass'],mass,rtol=1e-5,atol=1e-7)
                np.testing.assert_allclose(values['com'],com,rtol=1e-5,atol=1e-7)
                np.testing.assert_allclose(values['inertia'],inertia,rtol=2e-4,atol=2e-9)
    world_ids = np.asarray(p['contact_world_ids'],dtype=int)
    friction = np.asarray(p['contact_friction'])
    assert set(world_ids) == set(range(512))
    np.testing.assert_allclose(friction[:,:2],np.repeat(np.asarray(p['sampled_mu'])[world_ids,None],2,1),rtol=0,atol=1e-6)
    mu = np.asarray(p['sampled_mu'])
    assert np.all((mu>=.65-1e-6)&(mu<=1.1+1e-6))
    np.testing.assert_allclose(mu[nominal],1.,rtol=0,atol=1e-6)
    domain = p['initial_state_audit']['domain']
    assert p['initial_state_audit']['observation']['shape'] == [512,270]
    for key,base,bounds in (('stiffness',8.,(.9,1.1)),('damping',.15,(.9,1.1)),
            ('motor_effort_limit',1.6671305,(.85,1.)),('motor_velocity_limit',5.235987756,(.85,1.))):
        values = np.asarray(domain['actuator_parameters'][key])
        assert values.shape == (512,10)
        assert np.all((values>=base*bounds[0]-1e-5)&(values<=base*bounds[1]+1e-5))
        np.testing.assert_allclose(values[nominal],base,rtol=0,atol=1e-6)
    for value in [domain['action_delay_steps'],*domain['measurement_delay_steps'].values()]:
        delay = np.asarray(value)
        assert delay.shape == (512,) and set(delay.tolist()) <= {0,1} and not delay[nominal].any()
    case = m['cases'][0]
    report = json.loads((run/'before_mixed_walk.json').read_text())
    result = assess(case,report,m['checkpoint'])
    scores,error = recompute(case,report,load_trace(run/'before_mixed_walk_motion.npz',report))
    assert result['passed'] == result['attempts'] == result['survivors'] == 16
    assert scores == m['results'][0]['per_environment_raw_recomputation']
    return dict(accepted_preflight=True,no_optimizer_update=True,
        parent_anchor_preflight_verified=anchored,
        declared_yaw_variant_verified=True,uniform_yaw_weight=weight,
        preflight_manifest_sha256=sha(run/'preflight_manifest.json'),
        all512x6000_force_ticks_recomputed=True,raw_dense_yaw_cost_recomputed=True,
        all512_worlds11_bodies3_backends3_property_snapshots_recomputed=True,
        loaded_model_and_optimizer_before_after_recomputed=True,
        cleanup_and_nominal_zero_forces_verified=True,original16_control_passed=16,
        scheduled_nonzero_pulses=int(scheduled.sum()),nonzero_submitted_robot_ticks=int(ticks.sum()),
        maximum_binding_error_N=float(np.abs(raw['bound_force']-raw['requested_force']).max()),
        maximum_dense_yaw_error=float(np.abs(raw['yaw_weighted_cost']-expected_yaw).max()),
        dense_yaw_cuda_float32_replay_exact=True,
        dense_yaw_float64_difference_is_diagnostic_only=True,
        maximum_control_metric_roundtrip_error=error,source_commit=m['source_commit'],
        analysis_source_sha256=sha(__file__),accepted=False,hardware_qualified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args = parser.parse_args()
    result = review(args.run)
    assert not (args.run/'preflight_review_source.py').exists()
    shutil.copy2(__file__,args.run/'preflight_review_source.py')
    with (args.run/'preflight_review.json').open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
