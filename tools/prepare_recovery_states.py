"""Select measured, stationary, physically settled fallen starts; do not alter heights/joints."""

import argparse
import json
from pathlib import Path

import numpy as np

from doublefeet_rl.parameters import JOINT_NAMES
from tools.prepare_robustness import PAYLOAD_SHA
from tools.recovery_geometry import templates
from tools.train_payload import sha


def select_states(report):
    if (report["task"] != "DoubleFeet-Recovery-v0" or not report["physics_finite"]
            or report["payload_sha256"] != PAYLOAD_SHA
            or report["joint_order"] != list(JOINT_NAMES)
            or set(report["template_ids"]) != {18, 37, 56, 75}):
        raise ValueError("Need the exact payload and an all-four-direction native geometry probe")
    bounds = templates()["joint_limits"]
    selected = []
    for row in report["settled_states"]:
        q = np.asarray(row["joint_position"])
        qd, velocity = np.asarray(row["joint_velocity"]), np.asarray(row["base_velocity"])
        position, quaternion = np.asarray(row["position"]), np.asarray(row["quat_xyzw"])
        gravity = np.asarray(row["gravity_body"])
        if (q.shape != (10,) or qd.shape != (10,) or velocity.shape != (6,)
                or position.shape != (3,) or quaternion.shape != (4,) or gravity.shape != (3,)
                or not np.isfinite(np.r_[q, qd, velocity, position, quaternion, gravity]).all()):
            raise ValueError("Invalid native settled-state dimensions or values")
        if (not row["stationary"] or abs(qd).max() >= .05 or np.linalg.norm(velocity[:3]) >= .01
                or np.linalg.norm(velocity[3:]) >= .05 or not .025 < position[2] < .10):
            continue
        if abs(gravity[0]) < .9 or abs(gravity[2]) > .3:
            continue  # exclude unstable perched-on-arm side poses
        if not np.isclose(np.linalg.norm(quaternion), 1, atol=1e-5):
            raise ValueError("Non-unit measured quaternion")
        if any(not .95*bounds[name]["lower"] <= q[i] <= .95*bounds[name]["upper"]
               for i, name in enumerate(JOINT_NAMES)):
            continue
        selected.append({**row, "family": "prone" if gravity[0] > 0 else "supine"})
    if any(sum(s["family"] == family for s in selected) < 2 for family in ("prone", "supine")):
        raise ValueError("Need at least two stationary samples in each prone/supine family")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite settled initialization candidates")
    report = json.loads(args.probe.read_text())
    states = select_states(report)
    result = {"states": states, "source_probe": str(args.probe.resolve()),
              "source_probe_sha256": sha(args.probe), "payload_sha256": PAYLOAD_SHA,
              "joint_order": list(JOINT_NAMES), "initialization_qualified": False,
              "recovery_qualified": False, "hardware_qualified": False,
              "status": "candidate_initializations_require_native_zero_action_revalidation",
              "initialization_semantics": (
                  "Only episode initialization; keep recorded z,q,orientation. "
                  "Recenter XY on flat floor and optionally rotate whole pose about world Z. "
                  "Set velocities to zero after measured stationarity; no mid-episode teleporting."
              )}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"states": len(states), "sha256": sha(args.output),
                      "prone": sum(s["family"] == "prone" for s in states),
                      "supine": sum(s["family"] == "supine" for s in states)}))


if __name__ == "__main__":
    main()
