import pytest
import torch

from doublefeet_rl.visual_servo import pursuit_image_target


@pytest.mark.parametrize('index',[0,1,2])
def test_selected_current_roi_and_fitted_fallback_are_read_only(index):
    near,far = torch.tensor([.1,-.2]),torch.tensor([.5,.4])
    centers = torch.tensor([[.11,.22,.33],[-.11,-.22,-.33]])
    valid = torch.ones(2,3,dtype=torch.bool)
    valid[1,index] = False
    before = [v.clone() for v in (near,far,centers,valid)]
    rng = torch.get_rng_state().clone()
    result = pursuit_image_target(near,far,centers,valid,index,True)
    fitted = [near,(near+far)/2,far][index]
    assert result[0]==centers[0,index] and result[1]==fitted[1]
    assert all(torch.equal(a,b) for a,b in zip(before,(near,far,centers,valid),strict=True))
    assert torch.equal(rng,torch.get_rng_state())


@pytest.mark.parametrize('index',[0,1,2])
def test_fit_only_retains_original_near_mid_far_semantics(index):
    near,far = torch.tensor([.1,-.2]),torch.tensor([.5,.4])
    result = pursuit_image_target(
        near,far,torch.zeros(2,3),torch.ones(2,3,dtype=torch.bool),index,False
    )
    assert torch.equal(result,[near,(near+far)/2,far][index])


@pytest.mark.parametrize('index',[-1,3,1.5,True])
def test_invalid_roi_is_rejected_before_ground_projection(index):
    with pytest.raises(ValueError,match='ROI'):
        pursuit_image_target(torch.zeros(2),torch.zeros(2),torch.zeros(2,3),
                             torch.ones(2,3,dtype=torch.bool),index)
