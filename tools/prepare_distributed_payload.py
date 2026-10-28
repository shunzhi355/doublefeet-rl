"""Create a NEW estimated distributed-payload USD, never modify old point controls.

The CAD AABB is an external envelope, NOT measured cavity or electronics geometry.
Uniform half/full-envelope distributions are sensitivity assumptions, not fitted
mass distributions or mathematical upper/lower bounds on real inertia.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from doublefeet_rl.payload_inertia import (
    combine_payload,
    compact_inertia,
    expand_compact_inertia,
    tensor_from_principal,
    vector3,
)
from tools.model_io import mesh_path, origin, read_robot, read_stl, transform, vector
from tools.prepare_payload import ROOT, SOURCE, body_properties

URDF = SOURCE.with_suffix(".urdf")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def base_envelope(urdf=URDF):
    root = read_robot(urdf)
    base = root.find("link[@name='base_link']")
    vertices, sources = [], {}
    for visual in base.findall("visual"):
        mesh = visual.find("geometry/mesh")
        if mesh is None:
            raise ValueError("Expected base visual meshes")
        path = mesh_path(mesh.get("filename"), urdf)
        values = read_stl(path) * vector(mesh.get("scale", "1 1 1"))
        vertices.append(transform(values, origin(visual.find("origin"))))
        sources[str(path.relative_to(ROOT))] = sha(path)
    if not vertices:
        raise ValueError("No base geometry")
    values = np.concatenate(vertices)
    lo, hi = values.min(0), values.max(0)
    return dict(
        lower_m=lo.tolist(),
        upper_m=hi.tolist(),
        center_m=((lo + hi) / 2).tolist(),
        dimensions_m=(hi - lo).tolist(),
        mesh_sha256=sources,
        urdf_sha256=sha(urdf),
        definition="Base visual axis-aligned bounding-box center in the runtime base frame",
        is_measured_payload_geometry=False,
        is_cavity_geometry=False,
    )


def estimated_spec(envelope, scale, center_mode, offset=(0, 0, 0)):
    if isinstance(scale, bool) or not math.isfinite(scale) or not 0 <= scale <= 1:
        raise ValueError("Envelope scale must be finite in[0,1]; zero is the point contrast")
    if center_mode not in ("existing-com", "cad-aabb-center"):
        raise ValueError("Explicit center convention required")
    offset = vector3(offset)
    center = np.zeros(3) if center_mode == "existing-com" else vector3(envelope["center_m"])
    center = center + offset
    dimensions = vector3(envelope["dimensions_m"]) * scale
    if np.any(center - dimensions / 2 < vector3(envelope["lower_m"]) - 1e-10) or np.any(
        center + dimensions / 2 > vector3(envelope["upper_m"]) + 1e-10
    ):
        raise ValueError("Estimated distribution extends outside the recorded CAD envelope")
    return dict(
        model="estimated_uniform_box" if scale else "explicit_point_control",
        added_mass_kg=1.0,
        envelope_scale=scale,
        center_mode=center_mode,
        payload_center_body_m=center.tolist(),
        dimensions_m=dimensions.tolist(),
        explicit_center_offset_m=offset.tolist(),
        geometry_changed=False,
        hardware_calibrated=False,
        user_intent="1kg distributed electronics, aim near body center",
        limitations=[
            "CAD AABB is neither measured cavity nor measured component mass distribution.",
            "Geometric center proxy is explicit; actual installed CoM is unmeasured.",
            "Uniform boxes are sensitivity cases, not strict inertia uncertainty bounds.",
            "No added collision geometry, mount compliance, component motion or thermal model.",
            "PLA sole reported; track possibly PVC; no friction coefficient inferred here.",
        ],
    )


def attribute_snapshot(stage, ignored):
    from pxr import Usd

    return {
        str(attr.GetPath()): repr(attr.Get())
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
        for attr in prim.GetAttributes()
        if str(attr.GetPath()) not in ignored
    }


def prepare(output, *, scale, center_mode, offset=(0, 0, 0)):
    from pxr import Gf, Sdf, Usd, UsdPhysics

    output = Path(output).resolve()
    report_path = output.with_suffix(".json")
    if output == SOURCE or output.exists() or report_path.exists():
        raise ValueError("Choose new USD/report paths; refusing overwrite")
    if output.suffix not in (".usd", ".usdc", ".usda"):
        raise ValueError("Expected a USD output")
    envelope = base_envelope()
    report = estimated_spec(envelope, scale, center_mode, offset)
    original_hash = sha(SOURCE)
    layer = Sdf.Layer.CreateAnonymous("distributed_payload.usda")
    layer.TransferContent(Sdf.Layer.FindOrOpen(str(SOURCE)))
    stage = Usd.Stage.Open(layer)
    before = body_properties(stage)
    base = before["base_link"]
    if not np.isclose(base["mass_kg"], 0.297231804589582, rtol=1e-6):
        raise ValueError("Expected ORIGINAL unloaded base; refusing double addition")
    old_tensor = tensor_from_principal(base["diagonal_inertia_kg_m2"], base["principal_axes_xyzw"])
    prim = stage.GetPrimAtPath(base["path"])
    native_inertia = prim.GetAttribute("newton:inertia")
    if not native_inertia or str(native_inertia.GetTypeName()) != "double[]":
        raise ValueError("Pinned Newton asset must expose its authoritative full inertia")
    native_before = list(native_inertia.Get())
    native_tensor = expand_compact_inertia(native_before)
    np.testing.assert_allclose(old_tensor, native_tensor, rtol=1e-4, atol=1e-9)
    old_tensor = native_tensor
    inertial = read_robot(URDF).find("link[@name='base_link']/inertial")
    values = {k: float(v) for k, v in inertial.find("inertia").attrib.items()}
    urdf_tensor = np.array(
        [
            [values["ixx"], values["ixy"], values["ixz"]],
            [values["ixy"], values["iyy"], values["iyz"]],
            [values["ixz"], values["iyz"], values["izz"]],
        ]
    )
    rotation = origin(inertial.find("origin"))[:3, :3]
    np.testing.assert_allclose(
        old_tensor, rotation @ urdf_tensor @ rotation.T, rtol=1e-4, atol=1e-9
    )
    combined = combine_payload(
        base["mass_kg"],
        base["com_m"],
        old_tensor,
        1.0,
        report["payload_center_body_m"],
        report["dimensions_m"],
    )
    api = UsdPhysics.MassAPI(stage.GetPrimAtPath(base["path"]))
    attrs = [
        api.GetMassAttr(),
        api.GetCenterOfMassAttr(),
        api.GetDiagonalInertiaAttr(),
        api.GetPrincipalAxesAttr(),
    ]
    ignored = {str(attr.GetPath()) for attr in [*attrs, native_inertia]}
    unchanged = attribute_snapshot(stage, ignored)
    q = combined["principal_axes_xyzw"]
    for attr, value in zip(
        attrs,
        [
            combined["mass_kg"],
            Gf.Vec3f(*combined["com_m"]),
            Gf.Vec3f(*combined["diagonal_inertia_kg_m2"]),
            Gf.Quatf(q[3], Gf.Vec3f(*q[:3])),
        ],
        strict=True,
    ):
        attr.Set(value)
    # Newton1.5 import_usd gives this tensor precedence over the standard MassAPI.
    # Update BOTH representations; leaving this alias stale silently keeps old dynamics.
    native_inertia.Set(compact_inertia(combined["inertia_body_kg_m2"]))
    stage.GetDefaultPrim().SetCustomDataByKey("distributed_payload_estimate", json.dumps(report))
    output.parent.mkdir(parents=True, exist_ok=True)
    if not layer.Export(str(output)):
        raise RuntimeError("USD export failed")
    reopened = Usd.Stage.Open(str(output))
    assert attribute_snapshot(reopened, ignored) == unchanged
    after = body_properties(reopened)
    for name, row in before.items():
        if name != "base_link":
            assert after[name] == row
    loaded = after["base_link"]
    actual_tensor = tensor_from_principal(
        loaded["diagonal_inertia_kg_m2"], loaded["principal_axes_xyzw"]
    )
    native_after = list(reopened.GetPrimAtPath(base["path"]).GetAttribute("newton:inertia").Get())
    np.testing.assert_allclose(
        expand_compact_inertia(native_after), combined["inertia_body_kg_m2"], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(actual_tensor, combined["inertia_body_kg_m2"], rtol=2e-5, atol=1e-9)
    np.testing.assert_allclose(loaded["com_m"], combined["com_m"], rtol=1e-6, atol=1e-9)
    assert np.isclose(loaded["mass_kg"], combined["mass_kg"], rtol=1e-6)
    assert sha(SOURCE) == original_hash
    report.update(
        source_usd=str(SOURCE),
        source_sha256=original_hash,
        payload_usd=str(output),
        payload_sha256=sha(output),
        envelope=envelope,
        bodies_before=before,
        bodies_after=after,
        original_total_mass_kg=sum(row["mass_kg"] for row in before.values()),
        loaded_total_mass_kg=sum(row["mass_kg"] for row in after.values()),
        combined_analytic=combined,
        original_base_inertia_body_kg_m2=old_tensor.tolist(),
        newton_inertia_before_compact=native_before,
        newton_inertia_after_compact=native_after,
        newton_and_standard_usd_inertia_synchronized=True,
        all_other_usd_attribute_values_unchanged=True,
        source_sha256s={
            str(Path(__file__).relative_to(ROOT)): sha(__file__),
            "src/doublefeet_rl/payload_inertia.py": sha(
                ROOT / "src/doublefeet_rl/payload_inertia.py"
            ),
        },
    )
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--envelope-scale", type=float, required=True)
    parser.add_argument("--center-mode", choices=("existing-com", "cad-aabb-center"), required=True)
    parser.add_argument("--offset", type=float, nargs=3, default=(0, 0, 0))
    args = parser.parse_args()
    report = prepare(
        args.output, scale=args.envelope_scale, center_mode=args.center_mode, offset=args.offset
    )
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "payload_usd",
                    "payload_sha256",
                    "dimensions_m",
                    "payload_center_body_m",
                    "combined_analytic",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
