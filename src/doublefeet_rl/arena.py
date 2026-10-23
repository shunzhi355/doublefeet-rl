"""Measured stadium-track geometry, shared by USD generation and offline rendering.

Lengths are metres. Radii refer to the centres of the painted lines. The 20 mm
paint width and 40 mm board thickness are modelling assumptions, not dimensions
specified in the supplied drawing. Paint is visual only; the board top is z=0.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

TRACK_DIR = Path(__file__).resolve().parent / "assets" / "data" / "track"


@dataclass(frozen=True)
class TrackSpec:
    board_length: float = 3.660
    board_width: float = 2.440
    straight_length: float = 1.220
    inner_radius: float = 0.520
    center_radius: float = 0.770
    outer_radius: float = 1.020
    line_width: float = 0.020
    frame_width: float = 0.010
    board_thickness: float = 0.040
    paint_bottom: float = 0.0003
    paint_top: float = 0.0006
    arc_segments: int = 192

    def validate(self):
        values = [v for v in asdict(self).values()]
        if not all(np.isfinite(v) and v > 0 for v in values):
            raise ValueError("Track dimensions must be positive and finite")
        if not self.inner_radius < self.center_radius < self.outer_radius:
            raise ValueError("Expected inner < center < outer radius")
        if not np.isclose(self.center_radius, (self.inner_radius + self.outer_radius) / 2):
            raise ValueError("Center line must bisect the track width")
        if self.line_width >= min(self.inner_radius, self.track_width / 2):
            raise ValueError("Paint is too wide for this track")
        if self.board_length <= self.straight_length + 2 * self.outer_radius + self.line_width:
            raise ValueError("Track exceeds board length")
        if self.board_width <= 2 * self.outer_radius + self.line_width:
            raise ValueError("Track exceeds board width")
        if self.frame_width * 2 >= min(self.board_length, self.board_width):
            raise ValueError("Border paint exceeds board")
        if self.paint_bottom >= self.paint_top or self.arc_segments < 16:
            raise ValueError("Invalid paint height or curve resolution")
        if not isinstance(self.arc_segments, int):
            raise ValueError("arc_segments must be an integer")

    @property
    def track_width(self):
        return self.outer_radius - self.inner_radius

    @property
    def centerline_length(self):
        return 2 * self.straight_length + 2 * np.pi * self.center_radius

    @property
    def spawn_xy(self):
        # 150 mm past the start line, facing +X on the upper straight.
        return (-self.straight_length / 2 + 0.15, self.center_radius)

    def metadata(self):
        return {
            "units": "metres",
            "source": "User-supplied dimensioned track drawing, 2026-10-23",
            "dimensions": asdict(self),
            "track_width_m": self.track_width,
            "centerline_length_m": self.centerline_length,
            "longitudinal_margin_m": (
                self.board_length - self.straight_length - 2 * self.outer_radius
            )
            / 2,
            "lateral_margin_m": (self.board_width - 2 * self.outer_radius) / 2,
            "spawn_xy_m": self.spawn_xy,
            "assumptions": [
                "Dimensions and radii refer to paint centre lines, not stroke edges.",
                "Line width 20 mm, outer rectangular border 10 mm: not specified in drawing.",
                "Board thickness 40 mm extends below z=0; not a raised obstacle course.",
                "Paint is offset by 0.3-0.6 mm for display only and has no collision.",
                "Start is on the upper-left tangent; illustrative forward direction is +X.",
            ],
        }


SPEC = TrackSpec()


def capsule_loop(radius, spec=SPEC):
    """Counterclockwise XY loop with exact tangent points; no duplicate endpoint."""
    spec.validate()
    if radius <= 0:
        raise ValueError("Radius must be positive")
    right = np.linspace(-np.pi / 2, np.pi / 2, spec.arc_segments + 1)
    left = np.linspace(np.pi / 2, 3 * np.pi / 2, spec.arc_segments + 1)
    angles = np.concatenate((right, left))
    centers_x = np.repeat([spec.straight_length / 2, -spec.straight_length / 2], len(right))
    return np.column_stack((centers_x + radius * np.cos(angles), radius * np.sin(angles)))


def rectangle_loop(length, width):
    return np.array(
        [
            [-length / 2, -width / 2],
            [length / 2, -width / 2],
            [length / 2, width / 2],
            [-length / 2, width / 2],
        ]
    )


@dataclass
class ArenaMesh:
    name: str
    points: np.ndarray
    faces: np.ndarray
    color: tuple[float, float, float]
    collision: bool = False


def ring_mesh(name, outer, inner, spec=SPEC):
    """Closed thin visual strip; no physics collision is attached."""
    n = len(outer)
    if inner.shape != outer.shape:
        raise ValueError("Inner/outer loops must have corresponding vertices")
    points = np.concatenate(
        [
            np.column_stack((loop, np.full(n, z)))
            for z in (spec.paint_bottom, spec.paint_top)
            for loop in (outer, inner)
        ]
    )
    quads = []
    for i in range(n):
        j = (i + 1) % n
        quads.extend(
            [
                (2 * n + i, 2 * n + j, 3 * n + j, 3 * n + i),  # top
                (i, n + i, n + j, j),  # bottom
                (i, j, 2 * n + j, 2 * n + i),  # outside
                (n + i, 3 * n + i, 3 * n + j, n + j),  # inside
            ]
        )
    faces = np.array([tri for a, b, c, d in quads for tri in ((a, b, c), (a, c, d))])
    return ArenaMesh(name, points, faces, (0.018, 0.023, 0.030))


def box_mesh(name, lower, upper, color, collision=False):
    x0, y0, z0 = lower
    x1, y1, z1 = upper
    points = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ]
    )
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    faces = np.array([tri for a, b, c, d in quads for tri in ((a, b, c), (a, c, d))])
    return ArenaMesh(name, points, faces, color, collision)


def arena_meshes(spec=SPEC):
    spec.validate()
    meshes = [
        box_mesh(
            "Board",
            (-spec.board_length / 2, -spec.board_width / 2, -spec.board_thickness),
            (spec.board_length / 2, spec.board_width / 2, 0.0),
            (0.93, 0.94, 0.95),
            True,
        )
    ]
    for name, radius in (
        ("InnerLine", spec.inner_radius),
        ("CenterLine", spec.center_radius),
        ("OuterLine", spec.outer_radius),
    ):
        meshes.append(
            ring_mesh(
                name,
                capsule_loop(radius + spec.line_width / 2, spec),
                capsule_loop(radius - spec.line_width / 2, spec),
                spec,
            )
        )
    meshes.append(
        ring_mesh(
            "Boundary",
            rectangle_loop(spec.board_length, spec.board_width),
            rectangle_loop(
                spec.board_length - 2 * spec.frame_width, spec.board_width - 2 * spec.frame_width
            ),
            spec,
        )
    )
    start_x = -spec.straight_length / 2
    meshes.append(
        box_mesh(
            "StartFinish",
            (start_x - spec.line_width / 2, spec.inner_radius, spec.paint_bottom),
            (start_x + spec.line_width / 2, spec.outer_radius, spec.paint_top + 0.0001),
            (0.018, 0.023, 0.030),
        )
    )
    return meshes
