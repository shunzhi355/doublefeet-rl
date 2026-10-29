"""Keep full98/208-input training checkpoints and use native actor-only inference."""

import torch

from doublefeet_rl.command_scaling import _validate_mlp


def load_inference_checkpoint(runner, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    width = checkpoint["critic_state_dict"]["mlp.0.weight"].shape[1]
    current_width = runner.alg._raw_critic.state_dict()["mlp.0.weight"].shape[1]
    if width == current_width:
        runner.load(str(path))
        return None
    infos = checkpoint.get("infos") or {}
    actor_dimension = checkpoint['actor_state_dict']['mlp.0.weight'].shape[1]
    current_actor_dimension = runner.alg._raw_actor.state_dict()['mlp.0.weight'].shape[1]
    # Native RSL save() writes infos=None unless its caller supplies metadata.
    #98/208 are fixed training layouts; validate both full networks.
    if (width not in (98, 208) or current_width != 47
            or infos.get("critic_dimension", width) != width
            or actor_dimension not in (270, 2700)
            or actor_dimension != current_actor_dimension
            or infos.get("actor_dimension", actor_dimension) != actor_dimension):
        raise ValueError("Unsupported actor/critic checkpoint combination")
    _validate_mlp(checkpoint["critic_state_dict"], width, 1, False)
    _validate_mlp(checkpoint["actor_state_dict"], actor_dimension, 10, True)
    _validate_mlp(runner.alg._raw_actor.state_dict(), actor_dimension, 10, True)
    if not all(torch.isfinite(v).all() for v in checkpoint["actor_state_dict"].values()):
        raise ValueError("Nonfinite actor")
    # The full training critic/Adam remain in the immutable checkpoint. Evaluation
    # uses only deterministic actor inference and never calls or trains the critic.
    runner.load(str(path), load_cfg={
        "actor": True, "critic": False, "optimizer": False, "iteration": False, "rnd": False,
    })
    return dict(actor_only=True, actor_dimension=actor_dimension, training_critic_dimension=width,
                evaluation_critic_unused=True, optimizer_loaded=False)
