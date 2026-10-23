"""Generate the measured track USD and a portable robot + track display scene."""

import json
import os
from pathlib import Path

import numpy as np

from doublefeet_rl.arena import SPEC, TRACK_DIR, arena_meshes
from doublefeet_rl.assets import ASSET_DIR
from doublefeet_rl.parameters import model_metadata


def prepare(directory=TRACK_DIR):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "arena.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Track")
    stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().SetCustomDataByKey("layout_json", json.dumps(SPEC.metadata(), sort_keys=True))
    floor_material = UsdShade.Material.Define(stage, "/Track/Materials/Floor")
    physics = UsdPhysics.MaterialAPI.Apply(floor_material.GetPrim())
    physics.CreateStaticFrictionAttr(1.0)
    physics.CreateDynamicFrictionAttr(1.0)
    physics.CreateRestitutionAttr(0.0)
    for item in arena_meshes():
        mesh = UsdGeom.Mesh.Define(stage, f"/Track/{item.name}")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(item.points.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr([3] * len(item.faces))
        mesh.CreateFaceVertexIndicesAttr(item.faces.flatten().tolist())
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*item.color)])
        mesh.CreateExtentAttr([Gf.Vec3f(*item.points.min(0)), Gf.Vec3f(*item.points.max(0))])
        material = UsdShade.Material.Define(stage, f"/Track/Materials/{item.name}Visual")
        shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Shader"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*item.color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
        binding.Bind(material)
        if item.collision:
            # Newton hides colliders when a hierarchy also has visual-only geometry.
            # Keep the white board visual separate, so the floor remains visible.
            collider = UsdGeom.Cube.Define(stage, "/Track/BoardCollider")
            collider.CreateSizeAttr(2.0)
            collider.AddTranslateOp().Set(Gf.Vec3d(0, 0, -SPEC.board_thickness / 2))
            collider.AddScaleOp().Set(
                Gf.Vec3d(SPEC.board_length / 2, SPEC.board_width / 2, SPEC.board_thickness / 2)
            )
            collider.CreatePurposeAttr("guide")
            UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
            UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(
                floor_material, materialPurpose="physics"
            )
    stage.GetRootLayer().Save()
    (directory / "layout.json").write_text(
        json.dumps(SPEC.metadata(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Separate assembled inspection scene. The training task loads arena.usda only.
    scene = Usd.Stage.CreateNew(str(directory / "scene.usda"))
    UsdGeom.SetStageUpAxis(scene, "Z")
    UsdGeom.SetStageMetersPerUnit(scene, 1.0)
    world = UsdGeom.Xform.Define(scene, "/World")
    scene.SetDefaultPrim(world.GetPrim())
    UsdGeom.Xform.Define(scene, "/World/Track").GetPrim().GetReferences().AddReference(
        "./arena.usda"
    )
    robot = UsdGeom.Xform.Define(scene, "/World/Robot")
    try:
        robot_reference = os.path.relpath(ASSET_DIR / "robot.usd", directory).replace("\\", "/")
    except ValueError:  # Windows custom outputs on a different drive cannot use relative paths.
        robot_reference = (ASSET_DIR / "robot.usd").as_posix()
    robot.GetPrim().GetReferences().AddReference(robot_reference)
    model = model_metadata()
    robot.AddTranslateOp().Set(
        Gf.Vec3d(*SPEC.spawn_xy, model["nominal_root_height_m"] + model["spawn_clearance_m"])
    )
    dome = UsdLux.DomeLight.Define(scene, "/World/Fill")
    dome.CreateIntensityAttr(250.0)
    sun = UsdLux.DistantLight.Define(scene, "/World/Key")
    sun.CreateIntensityAttr(1700.0)
    sun.CreateAngleAttr(7.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-35, -25, 0))
    camera = UsdGeom.Camera.Define(scene, "/World/Camera")
    camera.CreateFocalLengthAttr(42)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100))
    camera.AddTransformOp().Set(
        Gf.Matrix4d()
        .SetLookAt(Gf.Vec3d(3.4, -4.3, 4.5), Gf.Vec3d(0, 0, 0), Gf.Vec3d(0, 0, 1))
        .GetInverse()
    )
    scene.GetRootLayer().Save()
    print(f"Track asset: {path}\nInspection scene: {directory / 'scene.usda'}")
    return path


def check(directory=TRACK_DIR):
    from pxr import Usd, UsdGeom, UsdPhysics

    directory = Path(directory).resolve()
    stage = Usd.Stage.Open(str(directory / "arena.usda"))
    if not stage:
        raise RuntimeError("Missing track; run python -m tools.prepare_track")
    assert UsdGeom.GetStageUpAxis(stage) == "Z"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert json.loads(stage.GetDefaultPrim().GetCustomDataByKey("layout_json")) == json.loads(
        json.dumps(SPEC.metadata())
    ), "Track spec changed; regenerate arena"
    colliders = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert [p.GetName() for p in colliders] == ["BoardCollider"]
    board = (
        UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["guide"])
        .ComputeWorldBound(colliders[0])
        .ComputeAlignedRange()
    )
    np.testing.assert_allclose(
        board.GetMin(),
        [-SPEC.board_length / 2, -SPEC.board_width / 2, -SPEC.board_thickness],
        atol=1e-7,
        rtol=0,
    )
    np.testing.assert_allclose(
        board.GetMax(), [SPEC.board_length / 2, SPEC.board_width / 2, 0.0], atol=1e-7, rtol=0
    )
    assert json.loads((directory / "layout.json").read_text(encoding="utf-8")) == json.loads(
        json.dumps(SPEC.metadata())
    )
    assert not any(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in stage.Traverse())
    for item in arena_meshes():
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"/Track/{item.name}"))
        assert not mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
        np.testing.assert_allclose(np.array(mesh.GetPointsAttr().Get()), item.points, atol=1e-7)
        np.testing.assert_array_equal(mesh.GetFaceVertexIndicesAttr().Get(), item.faces.flatten())
    assert not any(stage.GetRootLayer().GetExternalReferences())
    scene = Usd.Stage.Open(str(directory / "scene.usda"))
    bodies = [p for p in scene.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    assert len(bodies) == 11, "Robot reference in assembled scene failed"
    print("Track checks passed: 6 meshes, 1 static collider, 11 robot bodies in assembled scene.")


if __name__ == "__main__":
    prepare()
    check()
