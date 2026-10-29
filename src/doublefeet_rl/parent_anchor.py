"""Training-only mean-action regularization before native PPO gradient clipping."""

import hashlib
import math
from copy import deepcopy

import torch


def mean_state_sha256(state):
    digest = hashlib.sha256()
    for name,value in sorted(state.items()):
        assert value.dtype==torch.float32 and torch.isfinite(value).all()
        digest.update(name.encode()+b'\0')
        digest.update(str(tuple(value.shape)).encode()+b'\0')
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class ParentActionAnchor:
    """Accumulate teacher gradients immediately after the native zero_grad call.

    Native PPO subsequently backpropagates its original loss, clips the combined
    gradient and performs its original optimizer step. No optimizer step, reward,
    rollout action, observation or native loss is replaced. This context is
    restricted to a nonrecurrent, unnormalised deterministic ELU actor MLP.
    """

    def __init__(self, actor_mlp, optimizer, *, coefficient, std, teacher=None):
        if not math.isfinite(coefficient) or not 0<=coefficient<=1:
            raise ValueError('Finite anchor coefficient in[0,1] required')
        if not math.isfinite(std) or std<=0:
            raise ValueError('Finite positive action scale required')
        self.actor, self.optimizer = actor_mlp, optimizer
        self.teacher = deepcopy(actor_mlp if teacher is None else teacher).eval()
        self.teacher.requires_grad_(False)
        if any(not isinstance(layer,(torch.nn.Linear,torch.nn.ELU))
               or getattr(layer,'inplace',False) for layer in self.teacher.children()):
            raise ValueError('Only deterministic non-inplace Linear/ELU teacher layers supported')
        self.coefficient, self.std = coefficient, std
        self.pending = None
        self.raw_losses = []
        self.applied = 0
        self.forward_calls = 0
        self._handle = None

    def __enter__(self):
        assert self._handle is None and self.pending is None
        self.raw_losses, self.applied, self.forward_calls = [], 0, 0
        self._had_override = 'zero_grad' in self.optimizer.__dict__
        self._override = self.optimizer.__dict__.get('zero_grad')
        original = self.optimizer.zero_grad

        def capture(_module, inputs, output):
            if not torch.is_grad_enabled() or not output.requires_grad:
                return
            self.forward_calls += 1
            if self.pending is not None:
                return  # Preserve the original PPO forward; mirror-loss forwards remain unchanged.
            with torch.no_grad():
                reference = self.teacher(inputs[0].detach())
            assert reference.shape==output.shape and reference.shape[-1]==10
            self.pending = ((output-reference)/self.std).square().mean()

        def zero_grad(*args,**kwargs):
            result = original(*args,**kwargs)
            assert self.pending is not None,'Actor forward must precede native zero_grad'
            loss, self.pending = self.pending, None
            self.raw_losses.append(float(loss.detach()))
            if self.coefficient:
                (self.coefficient*loss).backward(retain_graph=True)
            self.applied += 1
            return result

        self._handle = self.actor.register_forward_hook(capture)
        self.optimizer.zero_grad = zero_grad
        return self

    def __exit__(self, kind, _value, _traceback):
        self._handle.remove()
        self._handle = None
        if self._had_override:
            self.optimizer.zero_grad = self._override
        else:
            del self.optimizer.__dict__['zero_grad']
        if kind is None:
            assert self.pending is None and self.applied>0
        self.pending = None

    @property
    def mean_normalized_mse(self):
        assert self.raw_losses
        return sum(self.raw_losses)/len(self.raw_losses)
