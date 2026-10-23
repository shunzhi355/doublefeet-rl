"""Convert the prepared URDF using the same isolated importer as robot-lab."""

import argparse
import hashlib
import json
import os
import tempfile
from importlib.metadata import distribution
from pathlib import Path

from tools.prepare_model import DEFAULT_OUTPUT, prepare


def convert(directory=DEFAULT_OUTPUT):
    # Must be set before importing pxr: registers the importer's PhysX schemas.
    schemas = str(
        distribution("isaacsim-asset-isolated").locate_file(
            "isaacsim/asset/importer/utils/impl/schemas"
        )
    )
    old = os.environ.get("PXR_PLUGINPATH_NAME", "")
    os.environ["PXR_PLUGINPATH_NAME"] = schemas + (os.pathsep + old if old else "")
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    directory = Path(directory).resolve()
    metadata = json.loads((directory / "model.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="doublefeet-usd-") as temporary:
        config = URDFImporterConfig(
            urdf_path=str(directory / "robot.urdf"),
            usd_path=temporary,
            fix_base=False,
            allow_self_collision=True,
            merge_fixed_joints=False,
            collision_from_visuals=False,
            override_joint_stiffness=0.0,
            override_joint_damping=0.0,
            run_multi_physics_conversion=True,
        )
        stage = Usd.Stage.Open(URDFImporter(config).import_urdf())
        if stage is None:
            raise RuntimeError("URDF import produced no stage")
        root = stage.GetDefaultPrim()
        variants = root.GetVariantSet("Physics")
        if "mujoco" not in variants.GetVariantNames():
            raise RuntimeError("Importer did not produce the required mujoco physics variant")
        variants.SetVariantSelection("mujoco")
        root.SetCustomDataByKey(
            "prepared_urdf_sha256",
            hashlib.sha256(
                (directory / "robot.urdf").read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest(),
        )
        root.SetCustomDataByKey(
            "prepared_model_sha256",
            hashlib.sha256(
                (directory / "model.json").read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest(),
        )
        bodies = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        expected = set(metadata["source_to_runtime_links"].values())
        if set(bodies) != expected:
            raise RuntimeError(f"Imported bodies differ: {set(bodies)} vs {expected}")
        joints = [p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
        if {p.GetName() for p in joints} != set(metadata["joint_names"]):
            raise RuntimeError("Imported motor joint names differ")
        for prim in joints:
            joint = UsdPhysics.RevoluteJoint(prim)
            # Connected parts overlap at shafts by construction; other self-collisions remain.
            joint.CreateCollisionEnabledAttr(False)
            targets0, targets1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if targets0 and targets1:
                UsdPhysics.FilteredPairsAPI.Apply(
                    stage.GetPrimAtPath(targets0[0])
                ).CreateFilteredPairsRel().AddTarget(targets1[0])
            prim.AddAppliedSchema("MjcJointAPI")
            prim.CreateAttribute("mjc:solreflimit", Sdf.ValueTypeNames.DoubleArray).Set(
                [0.004, 1.0]
            )
            prim.CreateAttribute("mjc:solimplimit", Sdf.ValueTypeNames.DoubleArray).Set(
                [0.9999, 0.9999, 0.001, 0.5, 2.0]
            )
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        # Flatten references so deleting the temporary import directory cannot break assets.
        layer = stage.Flatten()
        layer.documentation = "DoubleFeet: floating base, ten LX824 motors, CAD inertials retained."
        output = directory / "robot.usd"
        candidate = directory / "robot.pending.usdc"
        layer.Export(str(candidate))
        reopened = Usd.Stage.Open(str(candidate))
        if not reopened:
            raise RuntimeError("Cannot reopen generated USD")
        # Empty asset paths are internal references used by instanced mesh prototypes.
        external = tuple(ref for ref in reopened.GetRootLayer().GetExternalReferences() if ref)
        if external:
            raise RuntimeError(f"Unexpected external layer references: {external}")
        del reopened
        os.replace(candidate, output)
    print(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepared-only",
        action="store_true",
        help="Use existing prepared URDF/metadata rather than regenerate",
    )
    args = parser.parse_args()
    if not args.prepared_only:
        prepare()
    convert()


if __name__ == "__main__":
    main()
