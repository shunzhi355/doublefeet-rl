"""Make checked, isolated payload/material fixtures; never overwrite baseline assets."""

import argparse
import json
import shutil
from pathlib import Path

from tools.train_payload import sha

MODEL_SHA = "ca64d72ea995f95d5dc40f9b1bb3794f9910f31d624a033cabd7b7eecc03a8cb"
PAYLOAD_SHA = "c2c1b5238c506c13cbf402f350f26b12bd120e5cd17beebc54e6753580a8767c"


def prepare(source_root, root):
    from pxr import Sdf, Usd

    output = root / "outputs/robust_inputs"
    output.mkdir(parents=True, exist_ok=True)
    for source, name, digest in (
        (source_root / "outputs/payload30_delivery_20261025/model_candidate.pt",
         "baseline_10687.pt", MODEL_SHA),
        (source_root / "outputs/payload30_delivery_20261025/payload.usd",
         "base_plus1kg.usd", PAYLOAD_SHA),
    ):
        assert sha(source) == digest
        target = output / name
        if target.exists():
            assert sha(target) == digest, "Refusing to overwrite a different fixture"
        else:
            shutil.copy2(source, target)
    arena = root / "src/doublefeet_rl/assets/data/track/arena.usda"
    original_sha = sha(arena)
    layer = Sdf.Layer.CreateAnonymous("arena_floor_mu0p2.usda")
    layer.TransferContent(Sdf.Layer.FindOrOpen(str(arena)))
    # Keep stage alive while editing the material.
    stage = Usd.Stage.Open(layer)
    material = stage.GetPrimAtPath("/Track/Materials/Floor")
    for name in ("physics:staticFriction", "physics:dynamicFriction"):
        attr = material.GetAttribute(name)
        assert attr.Get() == 1
        attr.Set(.2)
    target = output / "arena_floor_mu0p2.usda"
    if target.exists():
        assert Sdf.Layer.FindOrOpen(str(target)).ExportToString() == layer.ExportToString()
    else:
        layer.Export(str(target))
    assert sha(arena) == original_sha
    report = {"source_arena_sha256": original_sha, "arena_sha256": sha(target),
              "payload_sha256": PAYLOAD_SHA, "checkpoint_sha256": MODEL_SHA,
              "floor_mu": .2, "hardware_qualified": False}
    report_path = output / "fixtures.json"
    if report_path.exists():
        assert json.loads(report_path.read_text()) == report
    else:
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.baseline_root.resolve(), Path(__file__).resolve().parents[1])))
