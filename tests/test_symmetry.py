import numpy as np
import pytest
import torch
from tools.model_io import origin, read_robot, vector

from doublefeet_rl.assets import ASSET_DIR
from doublefeet_rl.parameters import ACTION_SCALE, JOINT_NAMES
from doublefeet_rl.symmetry import augment_mirror, mirror_motors, mirror_observation


@pytest.mark.parametrize("dimension", [47, 220])
def test_mirror_is_involution_without_mutating_history(dimension):
    value = torch.randn(3, 2, dimension)
    saved = value.clone()
    torch.testing.assert_close(mirror_observation(mirror_observation(value)), value)
    torch.testing.assert_close(value, saved)


def test_polar_axial_clock_and_history_layout():
    value = torch.arange(220).reshape(1, 220).float()
    mirrored = mirror_observation(value)
    torch.testing.assert_close(
        mirrored[:, :15].reshape(1, 5, 3),
        value[:, :15].reshape(1, 5, 3) * torch.tensor([-1, 1, -1]),
    )
    torch.testing.assert_close(
        mirrored[:, 15:30].reshape(1, 5, 3),
        value[:, 15:30].reshape(1, 5, 3) * torch.tensor([1, -1, 1]),
    )
    torch.testing.assert_close(
        mirrored[:, 145:195].reshape(1, 5, 10), mirror_motors(value[:, 145:195].reshape(1, 5, 10))
    )
    torch.testing.assert_close(
        mirrored[:, 210:].reshape(1, 5, 2), value[:, 210:].reshape(1, 5, 2).flip(-1)
    )
    torch.testing.assert_close(
        mirror_motors(torch.tensor(ACTION_SCALE)).abs(), torch.tensor(ACTION_SCALE)
    )


def test_rsl_extension_original_first_and_optional_inputs():
    tensordict = pytest.importorskip("tensordict")
    obs = tensordict.TensorDict(
        {"policy": torch.randn(4, 220), "critic": torch.randn(4, 47)}, batch_size=[4]
    )
    actions = torch.randn(4, 10)
    augmented, act = augment_mirror(None, obs, actions)
    assert augmented.batch_size == torch.Size([8])
    torch.testing.assert_close(augmented["policy"][:4], obs["policy"])
    torch.testing.assert_close(augmented["critic"][4:], mirror_observation(obs["critic"]))
    torch.testing.assert_close(act[4:], mirror_motors(actions))
    assert augment_mirror(None, None, actions)[0] is None
    assert augment_mirror(None, obs, None)[1] is None


def test_motor_signs_match_packaged_cad_kinematics_to_export_tolerance():
    robot = read_robot(ASSET_DIR / "robot.urdf")

    def frames(q):
        result = {"base_link": np.eye(4)}
        positions = dict(zip(JOINT_NAMES, q, strict=True))
        for joint in robot.findall("joint"):
            x, y, z = vector(joint.find("axis").get("xyz"))
            cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            angle = positions[joint.get("name")]
            rotation = np.eye(4)
            rotation[:3, :3] += np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)
            result[joint.find("child").get("link")] = (
                result[joint.find("parent").get("link")] @ origin(joint.find("origin")) @ rotation
            )
        return result

    reflection = np.diag([1, -1, 1])
    rng = np.random.default_rng(12)
    for _ in range(12):
        q = rng.uniform(-1, 1, 10) * ACTION_SCALE
        original = frames(q)
        mirrored = frames(mirror_motors(torch.tensor(q)).numpy())
        for part in ("hip", "thigh", "shank", "foot", "arm"):
            expected, actual = original["right_" + part], mirrored["left_" + part]
            np.testing.assert_allclose(actual[:3, 3], reflection @ expected[:3, 3], atol=0.001)
            np.testing.assert_allclose(
                actual[:3, :3], reflection @ expected[:3, :3] @ reflection, atol=0.001
            )
