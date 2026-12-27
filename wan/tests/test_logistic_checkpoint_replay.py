"""Frozen logistic tracker replay must preserve input gradients across backward."""
import copy
from types import SimpleNamespace
import torch
from method.models.nextgan import GANVideoModel
from method.objectives.tracker import TextConditionedEnergyTracker


class Field(torch.nn.Module):
    loss_weight = 1.0
    def __init__(self):
        super().__init__()
        self.representor = SimpleNamespace(input_domain='latent')
        self.tracker = TextConditionedEnergyTracker(text_dim=6,feat_dim=4,hidden_dim=8,
            time_dim=8,depth=2,num_heads=2,compute_dtype='fp32',activation_checkpoint=True)
        with torch.no_grad():
            self.tracker.out_proj.weight.normal_(std=.02)
    def energy(self,tokens,text,t,mask,*,token_grid_shape):
        return self.tracker(text,tokens,t,mask,token_grid_shape=token_grid_shape)


def test_logistic_checkpoint_replay_matches_frozen_eager_gradient():
    torch.manual_seed(33)
    field = Field()
    eager = copy.deepcopy(field)
    for block in eager.tracker.spatial_blocks:
        block.activation_checkpoint = False
    text = torch.randn(2,3,6)
    time = torch.rand(2)
    original = torch.randn(2,4,4)
    gradients = []
    for value in [field,eager]:
        model = GANVideoModel.__new__(GANVideoModel)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(loss_mode='logistic')
        model.discriminators = torch.nn.ModuleList([value])
        model._tracker_context_parallel_group = lambda: None
        query = original.clone().requires_grad_()
        buffers = {n:b.clone() for n,b in value.tracker.named_buffers()}
        state = SimpleNamespace(graph_fake_tokens=[query],tracker_time=time,
            text_embeddings=text,text_mask=None,token_grids=[(1,2,2)])
        _,loss = model._compute_generator_step(state)
        loss.backward()
        assert query.grad is not None and torch.isfinite(query.grad).all()
        assert all(p.grad is None for p in value.tracker.parameters())
        for n,b in value.tracker.named_buffers():
            torch.testing.assert_close(b,buffers[n],rtol=0,atol=0)
        gradients.append(query.grad)
    torch.testing.assert_close(gradients[0],gradients[1],rtol=1e-5,atol=1e-6)
