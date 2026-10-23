"""Dimensioned plan and actual-mesh offscreen preview; no training/physics stepping.

Usage: uv run python -m tools.render_track [--plan-only] [--output-dir docs/images]
MuJoCo is used only as a static renderer. This does not validate Isaac Lab dynamics.
"""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from doublefeet_rl.arena import SPEC, arena_meshes, capsule_loop
from doublefeet_rl.assets import ASSET_DIR
from doublefeet_rl.parameters import model_metadata
from tools.model_io import mesh_path, origin, read_robot, zero_frames

ROOT = Path(__file__).resolve().parents[1]


def plan(output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch, Rectangle
    from matplotlib.path import Path as PlotPath

    fig, ax = plt.subplots(figsize=(11.8, 8.6), dpi=180)
    fig.patch.set_facecolor("#f6f7f8")
    ax.set_facecolor("#f6f7f8")
    spec = SPEC
    ax.add_patch(
        Rectangle(
            (-spec.board_length / 2, -spec.board_width / 2),
            spec.board_length,
            spec.board_width,
            facecolor="white",
            edgecolor="#17212b",
            linewidth=1.2,
        )
    )
    for radius in (spec.inner_radius, spec.center_radius, spec.outer_radius):
        outer = capsule_loop(radius + spec.line_width / 2)
        inner = capsule_loop(radius - spec.line_width / 2)[::-1]
        vertices = np.concatenate((outer, outer[:1], inner, inner[:1]))
        codes = (
            [PlotPath.MOVETO] + [PlotPath.LINETO] * (len(outer) - 1) + [PlotPath.CLOSEPOLY]
        ) * 2
        ax.add_patch(PathPatch(PlotPath(vertices, codes), facecolor="#151b23", linewidth=0))
    ax.add_patch(
        Rectangle(
            (-spec.straight_length / 2 - spec.line_width / 2, spec.inner_radius),
            spec.line_width,
            spec.track_width,
            color="#151b23",
            linewidth=0,
        )
    )
    ink, muted = "#22313f", "#687582"

    def dimension(a, b, label, offset=(0, 0)):
        ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "<->", "color": ink, "lw": 0.8})
        center = (np.asarray(a) + np.asarray(b)) / 2 + np.asarray(offset)
        ax.text(
            *center,
            label,
            ha="center",
            va="center",
            fontsize=10,
            color=ink,
            bbox={"facecolor": "#f6f7f8", "edgecolor": "none", "pad": 1.2},
        )

    for x in (-1.83, 1.83):
        ax.plot([x, x], [-1.24, -1.61], color=muted, lw=0.65)
    dimension((-1.83, -1.57), (1.83, -1.57), "3660", (0, -0.04))
    for x in (-0.61, 0.61):
        ax.plot([x, x], [-1.04, -1.42], color=muted, lw=0.65)
    dimension((-0.61, -1.37), (0.61, -1.37), "1220", (0, -0.04))
    for y in (-1.22, 1.22):
        ax.plot([1.85, 2.10], [y, y], color=muted, lw=0.65)
    dimension((2.04, -1.22), (2.04, 1.22), "2440", (0.02, 0))
    dimension((-1.83, 0), (-1.63, 0), "200", (0, 0.09))
    dimension((1.63, 0), (1.83, 0), "200", (0, 0.09))
    for a, b, label in ((0.52, 0.77, "250"), (0.77, 1.02, "250"), (1.02, 1.22, "200")):
        dimension((0, a), (0, b), label, (0.12, 0))
    for radius, angle, label in ((0.52, 135, "R520"), (0.77, 180, "R770"), (1.02, 225, "R1020")):
        vector = radius * np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        center = np.array([-0.61, 0])
        ax.annotate(
            "",
            xy=center + vector,
            xytext=center,
            arrowprops={"arrowstyle": "->", "lw": 0.8, "color": muted},
        )
        label_fraction = 0.55 if label == "R520" else 0.34
        pos = center + label_fraction * vector + np.array([0, 0.06])
        ax.text(*pos, label, fontsize=9, color=ink, ha="center", va="center")
    ax.plot([-0.61, -0.61], [-1.04, 1.04], color=muted, lw=0.6, ls=(0, (4, 4)), zorder=0)
    ax.annotate(
        "Start / finish",
        xy=(-0.61, 0.77),
        xytext=(-0.08, 0.24),
        fontsize=11,
        color=ink,
        ha="center",
        arrowprops={"arrowstyle": "-", "color": muted, "lw": 0.8},
    )
    ax.annotate(
        "Center guide",
        xy=(1.38, 0.0),
        xytext=(0.45, -0.10),
        fontsize=10,
        color=ink,
        ha="center",
        arrowprops={"arrowstyle": "-", "color": muted, "lw": 0.8},
    )
    ax.set_aspect("equal")
    ax.set_xlim(-2.02, 2.25)
    ax.set_ylim(-1.76, 1.50)
    ax.axis("off")
    fig.text(0.075, 0.945, "DOUBLEFEET  /  TRACK LAYOUT", fontsize=18, weight="bold", color=ink)
    fig.text(
        0.075, 0.909, "Dimensions in mm  |  Single 500 mm-wide track", fontsize=10, color=muted
    )
    fig.text(
        0.075,
        0.046,
        "20 mm line width assumed; black lines are paint, not obstacles.",
        fontsize=9,
        color=muted,
    )
    fig.subplots_adjust(left=0.045, right=0.96, bottom=0.085, top=0.88)
    fig.savefig(output / "track_plan.png", dpi=180)
    fig.savefig(output / "track_plan.svg")
    plt.close(fig)


def numbers(values):
    return " ".join(f"{float(value):.9g}" for value in np.asarray(values).flat)


def render_model(width, height):
    import mujoco

    root = ET.Element("mujoco", model="DoubleFeet track static render")
    ET.SubElement(root, "compiler", angle="radian", inertiafromgeom="false")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth=str(width), offheight=str(height))
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="4")
    ET.SubElement(
        visual,
        "headlight",
        ambient="0.34 0.34 0.34",
        diffuse="0.55 0.55 0.55",
        specular="0.12 0.12 0.12",
    )
    ET.SubElement(visual, "rgba", haze="0.17 0.20 0.24 1")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        name="sky",
        type="skybox",
        builtin="gradient",
        rgb1="0.19 0.23 0.28",
        rgb2="0.10 0.13 0.17",
        width="128",
        height="512",
    )
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(
        world,
        "light",
        pos="-1 -2 4",
        dir="0.2 0.3 -1",
        diffuse="0.8 0.8 0.8",
        specular="0.1 0.1 0.1",
        castshadow="true",
    )
    ET.SubElement(
        world,
        "light",
        pos="2 2 3",
        dir="-0.3 -0.3 -1",
        diffuse="0.35 0.35 0.35",
        castshadow="false",
    )
    ET.SubElement(
        world,
        "geom",
        name="StudioFloor",
        type="plane",
        pos="0 0 -0.041",
        size="200 200 0.01",
        rgba="0.19 0.23 0.28 1",
        contype="0",
        conaffinity="0",
    )
    for mesh in arena_meshes():
        ET.SubElement(
            asset,
            "mesh",
            name=mesh.name,
            vertex=numbers(mesh.points),
            face=" ".join(str(int(i)) for i in mesh.faces.flat),
        )
        ET.SubElement(
            world,
            "geom",
            name=mesh.name,
            type="mesh",
            mesh=mesh.name,
            rgba=numbers((*mesh.color, 1)),
            contype="0",
            conaffinity="0",
        )
    urdf_path = ASSET_DIR / "robot.urdf"
    robot = read_robot(urdf_path)
    frames = zero_frames(robot)
    metadata = model_metadata()
    translation = np.array(
        [*SPEC.spawn_xy, metadata["nominal_root_height_m"] + metadata["spawn_clearance_m"]]
    )
    blobs = {}
    for link in robot.findall("link"):
        name = link.get("name")
        for index, visual in enumerate(link.findall("visual")):
            path = mesh_path(visual.find("geometry/mesh").get("filename"), urdf_path)
            key = f"{name}_{index}"
            blobs[path.name] = path.read_bytes()
            ET.SubElement(asset, "mesh", name=key, file=path.name)
            frame = frames[name] @ origin(visual.find("origin"))
            quat = np.zeros(4)
            # MuJoCo XML expects wxyz (unlike the project's Isaac Lab rc1 xyzw tensors).
            mujoco.mju_mat2Quat(quat, frame[:3, :3].flatten())
            material = visual.find("material/color")
            rgba = material.get("rgba") if material is not None else "0.6 0.6 0.65 1"
            body = ET.SubElement(
                world, "body", name=key, pos=numbers(frame[:3, 3] + translation), quat=numbers(quat)
            )
            ET.SubElement(
                body, "geom", type="mesh", mesh=key, rgba=rgba, contype="0", conaffinity="0"
            )
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=blobs)


def perspective(output):
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    width, height = 2200, 1500
    model = render_model(width, height)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)  # Kinematics only: never call mj_step in this renderer.
    renderer = mujoco.Renderer(model, height, width)
    option = mujoco.MjvOption()
    option.flags[mujoco.mjtVisFlag.mjVIS_STATIC] = True
    font_path = Path("C:/Windows/Fonts/segoeui.ttf")
    font = (
        ImageFont.truetype(str(font_path), 32) if font_path.exists() else ImageFont.load_default(32)
    )
    small = (
        ImageFont.truetype(str(font_path), 23) if font_path.exists() else ImageFont.load_default(23)
    )
    views = [
        (
            "track_perspective.png",
            (0, 0, 0),
            5.7,
            -65,
            -50,
            "DOUBLEFEET / OVAL TRACK",
            "3.66 x 2.44 m  |  CAD robot at true scale",
        ),
        (
            "track_robot.png",
            (*SPEC.spawn_xy, 0.10),
            0.85,
            -55,
            -25,
            "DOUBLEFEET / START AREA",
            "Actual CAD meshes  |  Static pose, not a trained policy",
        ),
    ]
    try:
        for filename, target, distance, azimuth, elevation, title, subtitle in views:
            camera = mujoco.MjvCamera()
            camera.lookat[:] = target
            camera.distance = distance
            camera.azimuth = azimuth
            camera.elevation = elevation
            renderer.update_scene(data, camera=camera, scene_option=option)
            pixels = renderer.render().copy()
            image = Image.fromarray(pixels)
            draw = ImageDraw.Draw(image)
            draw.text((55, 44), title, font=font, fill=(242, 245, 248))
            draw.text((55, 92), subtitle, font=small, fill=(200, 210, 221))
            image.save(output / filename)
    finally:
        renderer.close()
    report = {
        "renderer": f"MuJoCo {mujoco.__version__} offscreen OpenGL",
        "physics_steps": 0,
        "robot_source": "packaged robot.urdf and original STL visual meshes",
        "field_source": "doublefeet_rl.arena.arena_meshes (also used by USD generator)",
        "robot_scale": 1.0,
        "dimensions": SPEC.metadata(),
    }
    (output / "track_render.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs/images")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plan(args.output_dir)
    if not args.plan_only:
        perspective(args.output_dir)
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()
