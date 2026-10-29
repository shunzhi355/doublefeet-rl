"""Training77 must retain fixed cases and wait for an exact completed preflight review."""

import json

import pytest
from tools.train_distributed_payload import development_cases
from tools.train_payload import sha
from tools.train_privileged_payload import (
    LINE_SETTINGS,
    LONG_TASKS,
    evaluation_cases,
    validate_preflight_review,
)


def test_all160_fixed_starts_unchanged_and_only_frozen76_line_settings_added(tmp_path):
    old = sum((list(group) for group in development_cases(tmp_path)), [])
    new = sum((list(group) for group in evaluation_cases(tmp_path)), [])
    assert len(old) == len(new) == 14
    fixed, line = 0, 0
    for previous, current in zip(old, new, strict=True):
        if 'LineFollow' not in current['task']:
            assert previous == current
            fixed += current['num_envs']
        else:
            line += current['num_envs']
            assert {k: v for k, v in previous.items() if k != 'overrides'} == {
                k: v for k, v in current.items() if k != 'overrides'}
            before = dict(value.split('=', 1) for value in previous['overrides'])
            after = dict(value.split('=', 1) for value in current['overrides'])
            assert after == before | LINE_SETTINGS
    assert (fixed, line) == (160, 32)


def reviewed_preflight(out):
    manifest = dict(status='awaiting_preflight_review')
    for filename, key in (('probe_privileged.json', 'privileged_probe_sha256'),
                          ('probe_payload.json', 'payload_probe_sha256')):
        (out/filename).write_text('{}')
        manifest[key] = sha(out/filename)
    for filename in ('manifest.json', 'preflight_manifest.json'):
        (out/filename).write_text(json.dumps(manifest))
    review = dict(accepted_preflight=True, no_optimizer_update=True,
        preflight_manifest_sha256=sha(out/'preflight_manifest.json'),
        critic_inputs_raw512x200_recomputed=True,
        all512_worlds11_bodies3_backends_properties_recomputed=True)
    path = out/'preflight_review.json'
    path.write_text(json.dumps(review))
    return manifest, review, path


@pytest.mark.parametrize('missing', [None, 'accepted_preflight', 'no_optimizer_update',
    'critic_inputs_raw512x200_recomputed',
    'all512_worlds11_bodies3_backends_properties_recomputed'])
def test_all_independent_review_proofs_required_before_training(tmp_path, missing):
    manifest, review, path = reviewed_preflight(tmp_path)
    if missing is None:
        assert validate_preflight_review(tmp_path, path, sha(path), manifest) == review
    else:
        review[missing] = False
        path.write_text(json.dumps(review))
        with pytest.raises(AssertionError):
            validate_preflight_review(tmp_path, path, sha(path), manifest)


@pytest.mark.parametrize('changed', ['manifest.json', 'probe_privileged.json',
                                    'probe_payload.json', 'preflight_manifest.json'])
def test_review_cannot_authorize_changed_preflight_files(tmp_path, changed):
    manifest, _, path = reviewed_preflight(tmp_path)
    (tmp_path/changed).write_text('{} ')
    with pytest.raises(AssertionError):
        validate_preflight_review(tmp_path, path, sha(path), manifest)


def test_long_cases_preserve_all_original_cases_except_explicit_history_task_ids(tmp_path):
    old = sum((list(group) for group in evaluation_cases(tmp_path)), [])
    new = sum((list(group) for group in evaluation_cases(tmp_path, long_history=True)), [])
    for previous, current in zip(old, new, strict=True):
        assert current == previous|{'task': LONG_TASKS[previous['task']]}


@pytest.mark.parametrize('missing', ['actor_history50_hashes_all201_verified',
    'old_actor270_on_same_latest5_outputs_verified', 'export2700_checked'])
def test_long_training_requires_history_shadow_actor_and_export_proofs(tmp_path, missing):
    manifest, review, path = reviewed_preflight(tmp_path)
    manifest['long_history'] = True
    (tmp_path/'parent_export').mkdir()
    (tmp_path/'parent_export/manifest.json').write_text('{}')
    manifest['parent_export_sha256'] = sha(tmp_path/'parent_export/manifest.json')
    for filename in ('manifest.json', 'preflight_manifest.json'):
        (tmp_path/filename).write_text(json.dumps(manifest))
    review['preflight_manifest_sha256'] = sha(tmp_path/'preflight_manifest.json')
    review.update(actor_history50_hashes_all201_verified=True,
        old_actor270_on_same_latest5_outputs_verified=True, export2700_checked=True)
    path.write_text(json.dumps(review))
    validate_preflight_review(tmp_path, path, sha(path), manifest)
    review[missing] = False
    path.write_text(json.dumps(review))
    with pytest.raises(AssertionError):
        validate_preflight_review(tmp_path, path, sha(path), manifest)


def test_variance_seed_cannot_train_without_its_independent_recomputation(tmp_path):
    manifest, review, path = reviewed_preflight(tmp_path)
    manifest['actor_variance_seed'] = True
    for filename in ('manifest.json', 'preflight_manifest.json'):
        (tmp_path/filename).write_text(json.dumps(manifest))
    review['preflight_manifest_sha256'] = sha(tmp_path/'preflight_manifest.json')
    review['new_actor_variance_seed_independently_recomputed'] = False
    path.write_text(json.dumps(review))
    with pytest.raises(AssertionError):
        validate_preflight_review(tmp_path, path, sha(path), manifest)
    review['new_actor_variance_seed_independently_recomputed'] = True
    path.write_text(json.dumps(review))
    validate_preflight_review(tmp_path, path, sha(path), manifest)
