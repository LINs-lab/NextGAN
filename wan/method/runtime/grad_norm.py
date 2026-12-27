"""Project gradient clipping built on public PyTorch 2.6 norm APIs.

DTensor norms must be materialized before scaling so callers receive the
global norm rather than a rank-local partial value. No pipeline-parallel
norm reduction is needed by the retained callers.
"""

from collections.abc import Iterable

import torch
from torch.distributed.tensor import DTensor


@torch.no_grad()
def clip_grad_norm_(
    parameters: torch.Tensor | Iterable[torch.Tensor],
    max_norm: float,
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
    foreach: bool | None = None,
) -> torch.Tensor:
    """Clip in place and return the complete pre-clipping gradient norm."""
    parameters = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    total_norm = torch.nn.utils.get_total_norm(
        gradients, norm_type=norm_type,
        error_if_nonfinite=error_if_nonfinite, foreach=foreach,
    )
    if isinstance(total_norm, DTensor):
        total_norm = total_norm.full_tensor()
    torch.nn.utils.clip_grads_with_norm_(
        parameters, max_norm=max_norm, total_norm=total_norm, foreach=foreach,
    )
    return total_norm
