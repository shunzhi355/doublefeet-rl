"""Export explicit220/270/2700 deterministic actor means; no hardware qualification."""

import argparse
import importlib.metadata
import json
import subprocess
from pathlib import Path

import torch

from doublefeet_rl.command_scaling import _validate_mlp, mlp_output
from tools.train_payload import sha

CONTRACTS = {"v2_scaled_220": 220, "v5_requested_action_memory_270": 270,
             "v15_long_history50_2700": 2700}


def actor_module(state, contract):
    if contract not in CONTRACTS:
        raise ValueError("Explicit supported observation contract required")
    dimension = CONTRACTS[contract]
    _validate_mlp(state, dimension, 10, True)
    if any(value.dtype != torch.float32 for value in state.values()):
        raise ValueError("Only the reviewed float32 actor is supported")
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Nonfinite actor weights")
    model = torch.nn.Sequential(
        torch.nn.Linear(dimension, 128),
        torch.nn.ELU(),
        torch.nn.Linear(128, 128),
        torch.nn.ELU(),
        torch.nn.Linear(128, 128),
        torch.nn.ELU(),
        torch.nn.Linear(128, 10),
    )
    model.load_state_dict(
        {k.removeprefix("mlp."): v for k, v in state.items() if k.startswith("mlp.")}
    )
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--contract", choices=tuple(CONTRACTS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.output.exists():
        parser.error("Fresh export directory required")
    root = Path(__file__).resolve().parents[1]
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=root).strip():
        raise ValueError("Commit exporter first")
    if sha(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("Checkpoint hash mismatch")
    import onnx
    from onnx.reference import ReferenceEvaluator

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint["actor_state_dict"]
    model = actor_module(state, args.contract)
    dimension = CONTRACTS[args.contract]
    args.output.mkdir(parents=True, exist_ok=False)
    jit_path, onnx_path = args.output / "actor.pt", args.output / "actor.onnx"
    scripted = torch.jit.script(model)
    scripted.save(str(jit_path))
    torch.onnx.export(
        model,
        (torch.zeros(1, dimension),),
        str(onnx_path),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=17,
        dynamo=False,
    )
    graph = onnx.load(str(onnx_path))
    onnx.checker.check_model(graph, full_check=True)
    def shape(value):
        return [d.dim_value for d in value.type.tensor_type.shape.dim]

    assert shape(graph.graph.input[0]) == [1, dimension]
    assert shape(graph.graph.output[0]) == [1, 10]
    evaluator = ReferenceEvaluator(graph)
    generator = torch.Generator().manual_seed(3348)
    observations = torch.cat(
        (
            torch.zeros(1, dimension),
            torch.randn(256, dimension, generator=generator),
            3 * torch.randn(256, dimension, generator=generator),
        )
    )
    errors = {"copied_mlp": 0.0, "reloaded_torchscript": 0.0, "onnx_reference": 0.0}
    loaded = torch.jit.load(str(jit_path), map_location="cpu").eval()
    with torch.inference_mode():
        for row in observations.split(1):
            expected = mlp_output(state, row)
            outputs = {
                "copied_mlp": model(row),
                "reloaded_torchscript": loaded(row),
                "onnx_reference": torch.from_numpy(evaluator.run(None, {"obs": row.numpy()})[0]),
            }
            for key, value in outputs.items():
                assert torch.isfinite(value).all()
                torch.testing.assert_close(value, expected, atol=1e-5, rtol=1e-5)
                errors[key] = max(errors[key], float((value - expected).abs().max()))
    if sha(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("Checkpoint changed during export")
    report = {
        "checkpoint_sha256": args.checkpoint_sha256,
        "contract": args.contract,
        "input": {"name": "obs", "shape": [1, dimension], "dtype": "float32"},
        "output": {
            "name": "actions",
            "shape": [1, 10],
            "dtype": "float32",
            "semantics": "raw deterministic actor mean",
        },
        "files": {"actor.pt": sha(jit_path), "actor.onnx": sha(onnx_path)},
        "source_sha256": sha(__file__),
        "samples": len(observations),
        "seed": 3348,
        "maximum_absolute_errors": errors,
        "absolute_tolerance": 1e-5,
        "relative_tolerance": 1e-5,
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "onnx", "numpy")},
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root)
        .decode()
        .strip(),
        "numeric_export_verified": True,
        "accepted_policy": False,
        "hardware_qualified": False,
        "scope": "CPU copied-MLP/TorchScript/ONNX ReferenceEvaluator equivalence on513synthetic "
        "inputs, not an OrangePi ONNXRuntime benchmark or behavioral acceptance. Caller must pack "
        "the exact history, scale commands, clip/scale/filter actions and apply independent safety "
        "checks. No servo/serial/IMU/camera driver included. No stochastic exploration exported.",
    }
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
