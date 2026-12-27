"""Preserve native rCM DMD gradient coverage after retiring its standalone control."""

import importlib
from types import SimpleNamespace

import torch


def test_native_dmd_gradient_updates_only_student(monkeypatch):
    native = importlib.import_module("method.models.rcm")
    g=torch.nn.Parameter(torch.tensor(.2))
    teacher=torch.nn.Parameter(torch.tensor(.9))
    critic=torch.nn.Parameter(torch.tensor(.4))
    real=torch.zeros(2,2,1,2,2)
    owner=SimpleNamespace(config=SimpleNamespace(max_simulation_steps_fake=4,teacher_guidance=1.,loss_scale_dmd=1.),
        get_effective_iteration=lambda i:i//6,
        backward_simulation=lambda condition,shape,n_steps,with_grad:(g.expand(shape),None),
        draw_training_time_D=lambda shape:torch.full(shape,.4),
        sync=lambda *args:args,
        denoise=lambda query,time,condition,net_type:SimpleNamespace(x0=(teacher if net_type=='teacher'else critic).expand_as(query)))
    randn=torch.randn
    monkeypatch.setattr(native.torch,'randn',lambda *args,**kwargs:randn(*args,**dict(kwargs,device='cpu')))
    _,loss=native.T2VDistillModel_rCM._student_dmd_step(owner,(real,None,None),5)
    endpoint=g.expand_as(real)
    update=(critic.detach().double()-teacher.detach().double())/(endpoint.detach().double()-teacher.detach().double()).abs().mean((1,2,3,4),keepdim=True).clamp_min(1e-5)
    expected=(endpoint.double()-(endpoint.double()-update).detach()).square().sum((1,2,3,4))
    torch.testing.assert_close(loss,expected)
    torch.testing.assert_close(torch.autograd.grad(loss.mean(),g)[0],torch.autograd.grad(expected.mean(),g)[0])
    assert teacher.grad is None and critic.grad is None
