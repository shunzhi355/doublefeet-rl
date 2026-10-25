"""Explicit optimizer/exploration restart; deterministic actor and critic stay bitwise identical."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch

from doublefeet_rl.command_scaling import _validate_mlp, mlp_output
from tools.train_payload import sha


def refresh(checkpoint):
    _validate_mlp(checkpoint["actor_state_dict"], 220, 10, True)
    _validate_mlp(checkpoint["critic_state_dict"], 47, 1, False)
    if any(
        not torch.isfinite(t).all()
        for key in ("actor_state_dict", "critic_state_dict")
        for t in checkpoint[key].values()
    ):
        raise ValueError("Nonfinite model")
    result = deepcopy(checkpoint)
    optimizer = result["optimizer_state_dict"]
    if not isinstance(optimizer.get("state"), dict) or not optimizer.get("param_groups"):
        raise ValueError("Expected verified Adam state structure")
    optimizer["state"] = {}
    for group in optimizer["param_groups"]:
        group["lr"] = 3e-5
    result["actor_state_dict"]["distribution.std_param"].fill_(0.04)
    result["infos"] = dict(checkpoint.get("infos") or {}) | {
        "optimizer_state_reset": True,
        "training_refresh": "Fixed0.04 training std and fixed3e-5 LR; actor/critic mean unchanged",
    }
    generator = torch.Generator().manual_seed(9481)
    for key, dimension in (("actor_state_dict", 220), ("critic_state_dict", 47)):
        for name, value in checkpoint[key].items():
            if name != "distribution.std_param":
                assert torch.equal(value, result[key][name])
        x = torch.randn(256, dimension, generator=generator)
        assert torch.equal(mlp_output(checkpoint[key], x), mlp_output(result[key], x))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        p.error("Refusing to overwrite a training input or its metadata")
    if sha(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("Reviewed source checkpoint checksum mismatch")
    original = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    result = refresh(original)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(result, stream)
    metadata = {
        "source_checkpoint": str(args.checkpoint.resolve()),
        "source_sha256": args.checkpoint_sha256,
        "output_sha256": sha(args.output),
        "source_std_parameters": original["actor_state_dict"]["distribution.std_param"].tolist(),
        "source_optimizer_lr": [g["lr"] for g in original["optimizer_state_dict"]["param_groups"]],
        "training_std": 0.04,
        "training_lr": 3e-5,
        "optimizer_moments_reset": True,
        "actor_and_critic_mean_bitwise_preserved": True,
        "not_a_new_trained_policy": True,
        "hardware_qualified": False,
    }
    with args.output.with_suffix(".json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
