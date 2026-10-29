"""Native PPO subclass; only adds the explicit frozen-parent training regularizer."""

import hashlib

import torch
from rsl_rl.algorithms import PPO

from doublefeet_rl.command_scaling import _validate_mlp
from doublefeet_rl.parent_anchor import ParentActionAnchor


def mean_state_sha256(state):
    digest = hashlib.sha256()
    for name,value in sorted(state.items()):
        assert value.dtype==torch.float32 and torch.isfinite(value).all()
        digest.update(name.encode()+b'\0')
        digest.update(str(tuple(value.shape)).encode()+b'\0')
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class ParentAnchoredPPO(PPO):
    def __init__(self,*args,parent_anchor_coefficient=.05,parent_anchor_std=.03,**kwargs):
        super().__init__(*args,**kwargs)
        assert not self.is_multi_gpu and self.rnd is None
        assert self.symmetry is None or not self.symmetry.use_data_augmentation
        assert not self.actor.is_recurrent and not self.critic.is_recurrent
        self.parent_anchor_coefficient = parent_anchor_coefficient
        self.parent_anchor_std = parent_anchor_std
        self.parent_anchor = None
        self.anchor_update_count = 0

    def load(self,loaded_dict,load_cfg,strict):
        assert self.parent_anchor is None,'Bounded continuation loads its parent exactly once'
        assert load_cfg is None and strict
        assert loaded_dict['iter']==26365,'Only the retained68 training parent is authorized'
        _validate_mlp(loaded_dict['actor_state_dict'],270,10,True)
        _validate_mlp(loaded_dict['critic_state_dict'],47,1,False)
        result = super().load(loaded_dict,load_cfg,strict)
        self.parent_anchor = ParentActionAnchor(self._raw_actor.mlp,self.optimizer,
            coefficient=self.parent_anchor_coefficient,std=self.parent_anchor_std)
        for name,value in self.parent_anchor.teacher.state_dict().items():
            assert torch.equal(value.cpu(),loaded_dict['actor_state_dict']['mlp.'+name].cpu())
        self.parent_mean_sha256 = mean_state_sha256(self.parent_anchor.teacher.state_dict())
        return result

    def update(self):
        assert self.parent_anchor is not None and self.actor is self._raw_actor
        with self.parent_anchor:
            losses = super().update()
        assert self.parent_anchor.applied==self.num_learning_epochs*self.num_mini_batches
        self.anchor_update_count += 1
        losses['parent_anchor_normalized_mse']=self.parent_anchor.mean_normalized_mse
        losses['parent_anchor_weighted']=self.parent_anchor_coefficient*losses[
            'parent_anchor_normalized_mse']
        return losses

    def save(self):
        assert self.parent_anchor is not None
        assert mean_state_sha256(self.parent_anchor.teacher.state_dict())==self.parent_mean_sha256
        result = super().save()
        result['parent_anchor_audit']=dict(updates=self.anchor_update_count,
            minibatch_gradient_accumulations=self.anchor_update_count*self.num_learning_epochs*
                self.num_mini_batches,parent_mean_sha256=self.parent_mean_sha256,
            coefficient=self.parent_anchor_coefficient,std=self.parent_anchor_std,
            teacher_unchanged=True,training_only=True)
        return result
