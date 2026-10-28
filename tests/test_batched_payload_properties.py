"""Multiworld indexing must work without assuming Newton/MJWarp body order."""

import numpy as np
import pytest
from tools.batched_payload_properties import body_indices


def test_scrambled_global_body_mapping_resolves_each_world_and_rejects_cross_world_swap():
    labels = [
        f"/World/envs/env_{world}/Robot/root/{name}"
        for world, name in ((1, "base_link"), (0, "foot"), (0, "base_link"), (1, "foot"))
    ]
    mapping = np.array([[-1, 1, 2], [-1, 3, 0]])
    newton, solver = body_indices(labels, ["base_link", "foot"], 2, mapping, (2, 3))
    assert newton["base_link"].tolist() == [2, 0]
    assert solver["base_link"].tolist() == [2, 5]
    assert solver["foot"].tolist() == [1, 4]
    mapping[0, 2], mapping[1, 2] = mapping[1, 2], mapping[0, 2]
    with pytest.raises(AssertionError):
        body_indices(labels, ["base_link", "foot"], 2, mapping, (2, 3))


def test_shared_solver_prototype_map_and_missing_or_duplicate_label_rejected():
    labels = [
        f"/World/envs/env_{world}/Robot/root/{name}"
        for world in range(2)
        for name in ("base_link", "foot")
    ]
    _, solver = body_indices(labels, ["base_link", "foot"], 2, [-1, 1, 0], (2, 3))
    assert solver["base_link"].tolist() == [2, 5]
    with pytest.raises(AssertionError):
        body_indices(labels[:-1], ["base_link", "foot"], 2, [-1, 1, 0], (2, 3))
    with pytest.raises(AssertionError):
        body_indices(labels + [labels[0]], ["base_link", "foot"], 2, [-1, 1, 0], (2, 3))
