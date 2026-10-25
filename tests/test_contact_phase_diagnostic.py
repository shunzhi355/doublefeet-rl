import torch
from tools.probe_gait_timing import contact_phase_diagnostic

from doublefeet_rl.gait_math import foot_phase, stance_probability


def test_phase_scan_detects_known_lead_without_mutating_clock_or_contacts():
    phase = (torch.arange(500).float() * 0.002)[:, None]
    duty = torch.full_like(phase, 0.7)
    contact = (stance_probability(foot_phase((phase[:, 0] + 0.06) % 1, duty[:, 0])) >= 0.5)[:, None]
    previous = phase.clone(), contact.clone()
    result = contact_phase_diagnostic(phase, duty, contact, 0.02)
    best = max(result["offline_label_shift_scan"], key=lambda r: sum(r["agreement_right_left"]))
    assert best["label_shift_seconds"] == 0.06 and best["agreement_right_left"] == [1.0, 1.0]
    assert torch.equal(phase, previous[0]) and torch.equal(contact, previous[1])
    assert sum(r["samples_right_left"][0] for r in result["unshifted_contact_phase_bins"]) == 500
