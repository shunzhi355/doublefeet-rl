"""Convert a trusted, explicitly identified v1 training checkpoint into v2 units.

Preserves actor/critic initial outputs algebraically, resets Adam moments, and
refuses to overwrite files. This does not convert to STM32 firmware.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from doublefeet_rl.command_scaling import convert_v1_checkpoint, verify_equivalence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-task", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.checkpoint.resolve() == args.output.resolve():
        parser.error("Refusing to overwrite any checkpoint")
    original = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    converted = convert_v1_checkpoint(original, source_task=args.source_task)
    errors = verify_equivalence(original, converted)
    converted["infos"].update(
        source_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        equivalence_max_abs_error=errors,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(converted, stream)
    print("CONVERSION", json.dumps(converted["infos"], indent=2))


if __name__ == "__main__":
    main()
