"""Three already-probed payload estimates, balanced inside existing curriculum strata."""

import hashlib
import json
from pathlib import Path

import torch

CASE_NAMES = ("original_point", "centered_half_box", "centered_full_box")
METADATA_HASHES = (
    "528f3ad66c1fc68c7cd5c9c2b06f49de400f235841264728d1ba36c96b470d4e",
    "1df68bfbe49ed1aef6a11cc4ef5fae6f43aae8f8f7a6b980c979dbe2452efa05",
    "a2c3b5adb7aa3dd672e6b435ffbf601db9a19fb6452a9eb0be42c7619a91676c",
)


def load_specs(directory):
    specs = []
    for name, digest in zip(CASE_NAMES, METADATA_HASHES, strict=True):
        data = (Path(directory) / (name + ".json")).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Unreviewed payload metadata: " + name)
        specs.append(json.loads(data))
    names = set(specs[0]["bodies_after"])
    for spec in specs[1:]:
        assert set(spec["bodies_after"]) == names
        for name in names - {"base_link"}:
            assert spec["bodies_after"][name] == specs[0]["bodies_after"][name]
        assert (
            abs(
                spec["bodies_after"]["base_link"]["mass_kg"]
                - specs[0]["bodies_after"]["base_link"]["mass_kg"]
            )
            < 1e-12
        )
    return specs


def stratified_cases(groups):
    """Cycle cases within JOINT strata; global-ID modulo aliases the stride6 lag focus."""
    if not groups or groups[0] is None:
        raise ValueError("Need the nominal cohort as first group")
    reference = groups[0]
    if reference.ndim != 1 or reference.dtype != torch.bool:
        raise ValueError("Expected full boolean cohort vectors")
    key = torch.zeros_like(reference, dtype=torch.long)
    for i, group in enumerate(groups):
        if group is not None:
            if group.shape != reference.shape or group.dtype != torch.bool:
                raise ValueError("Mismatched cohort")
            key += group.long() * (2**i)
    cases = torch.empty_like(key)
    for stratum in torch.unique(key, sorted=True):
        ids = (key == stratum).nonzero().flatten()
        cases[ids] = (torch.arange(len(ids), device=key.device) + stratum) % 3
    return cases, key
