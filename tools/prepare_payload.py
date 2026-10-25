"""Create a separate USD with a fixed point payload at the base's existing CoM.

No guessed payload dimensions: its intrinsic inertia is zero in this explicitly
limited approximation. Original base inertia, CoM, geometry and motor limits stay
unchanged. A finite-sized or offset real payload needs a different inertia model.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/doublefeet_rl/assets/data/doublefeet/robot.usd"


def point_payload_spec(base_mass, total_mass, added_mass):
    values = (base_mass, total_mass, added_mass)
    if not all(math.isfinite(v) and v > 0 for v in values) or total_mass < base_mass:
        raise ValueError("Masses must be positive, finite, and total >= base")
    return {
        "model": "fixed_point_mass_at_existing_base_com",
        "added_mass_kg": added_mass,
        "original_base_mass_kg": base_mass,
        "loaded_base_mass_kg": base_mass + added_mass,
        "original_total_mass_kg": total_mass,
        "loaded_total_mass_kg": total_mass + added_mass,
        "payload_intrinsic_inertia_kg_m2": [0.0, 0.0, 0.0],
        "geometry_changed": False,
        "hardware_calibrated": False,
        "limitations": [
            "User specifies payload near body centre; existing base CoM is used.",
            "No measured dimensions: point-mass approximation, not a finite object model.",
            "No mounting flexibility, offset, slosh, or additional collision geometry.",
        ],
    }


def body_properties(stage):
    from pxr import UsdPhysics

    result = {}
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        api = UsdPhysics.MassAPI(prim)
        quaternion = api.GetPrincipalAxesAttr().Get()
        result[prim.GetName()] = {
            "path": str(prim.GetPath()),
            "mass_kg": float(api.GetMassAttr().Get()),
            "com_m": list(api.GetCenterOfMassAttr().Get()),
            "diagonal_inertia_kg_m2": list(api.GetDiagonalInertiaAttr().Get()),
            "principal_axes_xyzw": [*quaternion.GetImaginary(), quaternion.GetReal()],
        }
    return result


def prepare(output, added_mass=1.0, source=SOURCE):
    from pxr import Sdf, Usd, UsdPhysics

    source, output = Path(source).resolve(), Path(output).resolve()
    report_path = output.with_suffix(".json")
    if output == source or output.exists() or report_path.exists():
        raise ValueError("Choose a new payload USD/report path; refusing overwrite")
    if output.suffix not in (".usd", ".usdc", ".usda"):
        raise ValueError("Output must be a USD file")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    layer = Sdf.Layer.CreateAnonymous("payload.usda")
    layer.TransferContent(Sdf.Layer.FindOrOpen(str(source)))
    stage = Usd.Stage.Open(layer)
    before = body_properties(stage)
    base = before["base_link"]
    for body in before.values():
        if not all(math.isfinite(v) and v > 0 for v in body["diagonal_inertia_kg_m2"]):
            raise ValueError("Expected explicit positive original inertias")
    report = point_payload_spec(
        base["mass_kg"], sum(b["mass_kg"] for b in before.values()), added_mass
    )
    api = UsdPhysics.MassAPI(stage.GetPrimAtPath(base["path"]))
    api.GetMassAttr().Set(report["loaded_base_mass_kg"])
    stage.GetDefaultPrim().SetCustomDataByKey("payload_approximation", json.dumps(report))
    output.parent.mkdir(parents=True, exist_ok=True)
    layer.Export(str(output))
    reopened = Usd.Stage.Open(str(output))
    after = body_properties(reopened)
    assert set(before) == set(after)
    for name, properties in before.items():
        for key, value in properties.items():
            if name == "base_link" and key == "mass_kg":
                assert math.isclose(after[name][key], value + added_mass, rel_tol=1e-6)
            else:
                assert after[name][key] == value, (name, key)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    report.update(
        source_usd=str(source), source_sha256=source_hash,
        payload_usd=str(output), payload_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        payload_center_body_m=base["com_m"], bodies_before=before, bodies_after=after,
    )
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--added-mass", type=float, default=1.0)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, args.added_mass), indent=2))


if __name__ == "__main__":
    main()
