"""Create an explicitly incompatible270-input training parent without overwriting the old policy."""

import argparse
import json
from pathlib import Path

import torch

from doublefeet_rl.action_memory import expand_checkpoint
from tools.refresh_training_state import refresh
from tools.train_payload import sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument(
        "--source-task",
        required=True,
        choices=(
            "DoubleFeet-CommandWalk-v2",
            "DoubleFeet-RobustWalk-v3",
            "DoubleFeet-BarrierWalk-v4",
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Refusing to overwrite an input or its metadata")
    if sha(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("Reviewed source checksum mismatch")
    original = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    result, error = expand_checkpoint(refresh(original))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(result, stream)
    metadata = {
        "source_checkpoint": str(args.checkpoint.resolve()),
        "source_sha256": args.checkpoint_sha256,
        "source_task": args.source_task,
        "output_sha256": sha(args.output),
        "observation_contract": "v5_requested_action_memory_270",
        "old_input_columns_and_other_mlp_weights_preserved": True,
        "new_input_columns_zero": True,
        "float32_max_action_error": error,
        "double_precision_equivalence_checked": True,
        "training_std": 0.04,
        "training_lr": 3e-5,
        "optimizer_moments_reset": True,
        "not_a_new_trained_policy": True,
        "hardware_qualified": False,
    }
    with args.output.with_suffix(".json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
