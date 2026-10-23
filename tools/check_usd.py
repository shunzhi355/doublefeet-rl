"""Check the packaged USD without a simulator or GPU."""

import hashlib
import json
from pathlib import Path

import numpy as np

from tools.prepare_model import DEFAULT_OUTPUT


def text_hash_variants(data):
    """Accept Git LF conversion of assets whose legacy hash was recorded on Windows.

    Only CRLF/LF differences are ignored; all other source changes still fail.
    """
    normalized = data.replace(b"\r\n", b"\n")
    return {
        hashlib.sha256(value).hexdigest()
        for value in (data, normalized, normalized.replace(b"\n", b"\r\n"))
    }


def check(directory=DEFAULT_OUTPUT):
    from pxr import Usd, UsdGeom, UsdPhysics

    directory = Path(directory).resolve()
    metadata = json.loads((directory / "model.json").read_text(encoding="utf-8"))
    stage = Usd.Stage.Open(str(directory / "robot.usd"))
    if stage is None:
        raise RuntimeError("No readable robot.usd; run python -m tools.prepare_usd")
    root = stage.GetDefaultPrim()
    for name, key in (
        ("robot.urdf", "prepared_urdf_sha256"),
        ("model.json", "prepared_model_sha256"),
    ):
        expected = text_hash_variants((directory / name).read_bytes())
        if root.GetCustomDataByKey(key) not in expected:
            raise RuntimeError(f"USD is stale relative to {name}; regenerate with prepare_usd")
    bodies = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    joints = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    assert set(bodies) == set(metadata["source_to_runtime_links"].values())
    assert set(joints) == set(metadata["joint_names"])
    assert UsdGeom.GetStageUpAxis(stage) == "Z"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    masses = [UsdPhysics.MassAPI(p).GetMassAttr().Get() for p in bodies.values()]
    assert np.isclose(sum(masses), metadata["mass_kg"], rtol=1e-5)
    for name, prim in joints.items():
        joint = UsdPhysics.RevoluteJoint(prim)
        limits = metadata["joint_limits"][name]
        assert np.isclose(joint.GetLowerLimitAttr().Get(), np.rad2deg(limits["lower"]))
        assert np.isclose(joint.GetUpperLimitAttr().Get(), np.rad2deg(limits["upper"]))
        assert joint.GetBody0Rel().GetTargets() and joint.GetBody1Rel().GetTargets()
    # A world-fixed joint would accidentally turn locomotion into a fixed-base problem.
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.FixedJoint):
            joint = UsdPhysics.FixedJoint(prim)
            assert joint.GetBody0Rel().GetTargets() and joint.GetBody1Rel().GetTargets()
    assert not any(stage.GetRootLayer().GetExternalReferences())
    # CAD meshes are instance proxies; ordinary Traverse() would skip their colliders.
    collisions = [
        p
        for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
        if p.HasAPI(UsdPhysics.CollisionAPI)
    ]
    assert len(collisions) == 13
    for prim in collisions:
        if prim.IsA(UsdGeom.Mesh):
            assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "convexHull"
    report = {
        "rigid_bodies": len(bodies),
        "motor_joints": len(joints),
        "collision_shapes": len(collisions),
        "mass_kg": sum(masses),
        "usd": str(directory / "robot.usd"),
        "checks": "passed",
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    check()
