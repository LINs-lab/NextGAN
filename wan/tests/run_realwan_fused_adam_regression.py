"""Distributed torchrun probe: small real Wan, LoRA, nested FSDP and GAN."""

import os
from types import SimpleNamespace
import torch
import torch.distributed as dist
from torch.distributed._composable.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.device_mesh import init_device_mesh
from method.models.nextgan import GANVideoModel
from method.backbones.wan21 import WanModel
from method.conditioning import TextCondition
from method.backbones.lora import LoRAConfig, inject_lora
from method.runtime.fused_adam_dtensor import FusedAdam
from method.runtime.optimizer_step import prepare_optimizer_step
from method.representations.latent_dit import LatentDiTRepresentor
from method.objectives.gan import VideoRepresentationDiscriminator
from test_gan_schedule import _trainer
from test_trainer_amp import _Scheduler

device=torch.device("cuda",int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group("nccl")
rank=dist.get_rank()
cfg=SimpleNamespace(grad_clip_enabled=True,grad_clip_norm=1.0)
moments=[]
for enabled in (False,True):
    p=torch.nn.Parameter(torch.tensor(1.0,device=device))
    opt=FusedAdam([p],lr=0.001,capturable=True,master_weights=True,betas=(0.9,0.99))
    scaler=torch.amp.GradScaler("cuda",enabled=enabled,init_scale=16.0)
    scaler.scale(p.square()).backward()
    prepare_optimizer_step(cfg,opt,scaler)
    scaler.step(opt)
    scaler.update()
    moments.append(float(opt.state[p]["exp_avg"]))
assert moments[0] == moments[1]
print("FUSED_AMP_PASS", rank, moments, flush=True)


p=torch.nn.Parameter(torch.tensor(1.0,device=device))
opt=FusedAdam([p],lr=0.01,weight_decay=0.1,capturable=True,master_weights=True)
scaler=torch.amp.GradScaler("cuda",init_scale=16.)
scaler.scale(p*float("inf")).backward()
cfg.grad_clip_sanitize_nonfinite=True
prepare_optimizer_step(cfg,opt,scaler)
before_inf=float(scaler._found_inf_per_device(opt)[device])
scaler.step(opt)
after_inf=float(scaler._found_inf_per_device(opt)[device])
scaler.update()
assert before_inf == after_inf == 1 and scaler.get_scale() == 8 and float(p) == 1
assert opt.param_groups[0]["step"].item() == 0
print("SANITIZED_OVERFLOW_PASS", rank, flush=True)

class RealWAN(GANVideoModel):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self._pending_tracker_reductions = []
        self._tracker_grad_buffer_pool = {}
        self.precision=torch.bfloat16
        self.config=SimpleNamespace(
            critic_steps=2,max_simulation_steps=4,loss_mode="nextgan",
            tracker_context_parallel=True,
            tracker_context_parallel_size=None,latent_feature_spatial_pool=(2,2),
            guidance_scale=1.0,rcm_sigma_max=1600.,
        )
        torch.manual_seed(73)
        self.net=WanModel(in_dim=4,out_dim=4,dim=64,ffn_dim=128,freq_dim=16,text_dim=6,
            num_heads=4,num_layers=2,text_len=4,patch_size=(1,1,1))
        inject_lora(self.net,LoRAConfig(enabled=True,rank=2))
        with torch.no_grad():
            # Scratch Wan heads are zero; use nonzero frozen u-head to exercise LoRA gradients.
            self.net.head.head.weight.normal_(std=0.05)
        self.net.to(device=device,dtype=self.precision)
        mesh=init_device_mesh("cuda",(dist.get_world_size(),))
        policy=MixedPrecisionPolicy(reduce_dtype=torch.float32)
        self.net.fully_shard(mesh=mesh,mp_policy=policy)
        fully_shard(self.net,mesh=mesh,mp_policy=policy,reshard_after_forward=True)
        self.net.enable_context_parallel(dist.group.WORLD)
        rep=LatentDiTRepresentor(layers=(1,)).to(device)
        rep.bind_model(self.net)
        field=VideoRepresentationDiscriminator(rep,force_math_attention=True,tracker=dict(
            hidden_dim=32,time_dim=8,depth=1,num_heads=4,compute_dtype="bfloat16",
            context_parallel_backend="ring",ring_math_dtype="bfloat16",energy_reduction="sum"))
        field.init_tracker(text_dim=6)
        field.tracker.set_context_parallel_group(dist.group.WORLD)
        field.tracker._replicated_grad_parameters=tuple(field.tracker.parameters())
        self.discriminators=torch.nn.ModuleList([field])
        self.optimizer_dict={
            "net":FusedAdam([p for p in self.net.parameters() if p.requires_grad],
                           lr=1e-4,capturable=True,master_weights=True),
            "discriminator":FusedAdam(field.tracker.parameters(),lr=1e-4,capturable=False),
        }
        self.scheduler_dict={k:_Scheduler() for k in self.optimizer_dict}
        self.set_gradient_accumulation_steps(2)
    def get_context_parallel_group(self):
        return dist.group.WORLD
    def _prepare_conditioned_batch(self,batch):
        clean=torch.full((1,4,1,4,4),batch["batch_id"]/100.,device=device,dtype=self.precision)
        text=torch.ones(1,4,6,device=device,dtype=self.precision)
        return clean,TextCondition(crossattn_emb=text),TextCondition(crossattn_emb=torch.zeros_like(text)),text,torch.ones(1,4,device=device,dtype=torch.bool)

for run in (0,):
    print("WAN_START",rank,run,flush=True)
    model=RealWAN()
    trainer=_trainer(2)
    trainer.config.trainer.grad_clip_enabled=True
    trainer.config.trainer.grad_clip_norm=1.0
    scaler=torch.amp.GradScaler("cuda",enabled=False)

    before_g={n:p.to_local().detach().clone() for n,p in model.net.named_parameters() if p.requires_grad}
    def before_step(module,opt,*args,**kwargs):
        if opt is not module.optimizer_dict["net"]: return
        norm=torch.zeros((),device=device)
        for p in module.net.parameters():
            if p.grad is not None:
                local=p.grad.to_local() if hasattr(p.grad,"to_local") else p.grad
                assert torch.isfinite(local).all()
                norm+=local.float().square().sum()
        dist.all_reduce(norm)
        assert float(norm)>0
        print("G_GRAD_NORM2",rank,run,float(norm),flush=True)
    trainer.callbacks.on_before_optimizer_step=before_step
    cursor=0
    for iteration in (1,2,3):
        for micro in range(6):

            if micro==4:
                frozen_d={n:v.detach().clone() for n,v in model.discriminators.state_dict().items()}
            out,loss,cursor=trainer.training_step(model,scaler,{"batch_id":iteration*6+micro},
                iteration=iteration,grad_accum_iter=cursor)

            assert torch.isfinite(loss)
            if micro>=4:
                for n,v in model.discriminators.state_dict().items():
                    torch.testing.assert_close(v,frozen_d[n],rtol=0,atol=0)
            print("WAN_MICRO",rank,run,iteration,micro,cursor,float(loss),flush=True)
        assert cursor==0
    assert model.scheduler_dict["net"].steps==3
    assert model.scheduler_dict["discriminator"].steps==6

    delta=torch.zeros((),device=device)
    for n,p in model.net.named_parameters():
        if n in before_g: delta+=(p.to_local().detach().float()-before_g[n].float()).square().sum()
    dist.all_reduce(delta)
    assert float(delta)>0
    print("WAN_PASS_NONZERO_UPDATE",rank,run,float(delta),flush=True)
    # Exercise the actual nested FSDP/LoRA optimizer through DCP as well.
    import copy
    import tempfile
    import torch.distributed.checkpoint as dcp
    from method.checkpointing.dcp import OptimizerWrapper
    paths = [tempfile.mkdtemp(prefix="realwan-optim-", dir="runs") if rank == 0 else None]
    dist.broadcast_object_list(paths)
    for key, module in (("net", model.net), ("discriminator", model.discriminators)):
        opt = model.optimizer_dict[key]
        wrapper = OptimizerWrapper(module, opt)
        saved = copy.deepcopy(wrapper.state_dict())
        dcp.save(saved, checkpoint_id=paths[0] + "/" + key)
        for state in opt.state.values():
            for tensor in state.values():
                tensor.zero_()
        wrapper.load_from_reader(dcp.FileSystemReader(paths[0] + "/" + key))
        restored = wrapper.state_dict()
        for name, value in saved.items():
            if isinstance(value, torch.Tensor):
                a = value.to_local() if hasattr(value, "to_local") else value
                b = restored[name].to_local() if hasattr(restored[name], "to_local") else restored[name]
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            else:
                assert value == restored[name]
    print("WAN_DCP_EXACT_PASS", rank, run, flush=True)
    del model,trainer
    torch.cuda.empty_cache()
dist.destroy_process_group()
