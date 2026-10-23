import torch

from doublefeet_rl.observations import TERM_DIMS, ObservationHistory, pack_frame
from doublefeet_rl.parameters import ACTOR_DIM, FRAME_DIM


def test_history_is_term_major_oldest_first_and_resets_independently():
    history = ObservationHistory(2)
    first = torch.arange(FRAME_DIM).float().repeat(2, 1)
    result = history.append(first)
    assert result.shape == (2, ACTOR_DIM)
    torch.testing.assert_close(result[0, :15], first[0, :3].repeat(5))
    next_frame = first + 100
    result = history.append(next_frame)
    torch.testing.assert_close(
        result[0, :15], torch.cat([first[0, :3].repeat(4), next_frame[0, :3]])
    )
    history.reset([0])
    result = history.append(first + 200)
    torch.testing.assert_close(result[0, :15], (first[0, :3] + 200).repeat(5))
    torch.testing.assert_close(result[1, :9], first[1, :3].repeat(3))


def test_pack_frame_scales_only_joint_velocity():
    terms = [torch.ones(1, size) for size in TERM_DIMS]
    result = pack_frame(*terms)
    assert result.shape == (1, 44)
    torch.testing.assert_close(result[:, 19:29], torch.full((1, 10), 0.05))
    torch.testing.assert_close(result[:, :19], torch.ones(1, 19))
