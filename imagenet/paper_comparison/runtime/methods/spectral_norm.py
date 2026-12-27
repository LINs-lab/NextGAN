"""Hold spectral normalization fixed during the scalar generator penalty."""
from contextlib import contextmanager
from torch.nn.utils.spectral_norm import SpectralNorm


@contextmanager
def freeze_spectral_norm_updates(module):
    """Freeze legacy SN power iterations, keeping weight gradients enabled.

    Eval-mode SN normally saves references to mutable u/v buffers for
    backward. Use private copies for this graph so a later training forward
    (or DDP buffer broadcast) cannot invalidate a deferred backward.
    Other training behavior is untouched. The trackers used here have no
    dropout or batch normalization.
    """
    states = []
    for child in module.modules():
        hooks = [
            hook for hook in child._forward_pre_hooks.values()
            if isinstance(hook, SpectralNorm)
        ]
        if hooks:
            buffers = {}
            for hook in hooks:
                for suffix in ("_u", "_v"):
                    name = hook.name + suffix
                    original = getattr(child, name)
                    buffers[name] = original
                    setattr(child, name, original.detach().clone())
            states.append((child, child.training, buffers))
            child.training = False
    try:
        yield
    finally:
        for child, training, buffers in states:
            for name, original in buffers.items():
                setattr(child, name, original)
            child.training = training
