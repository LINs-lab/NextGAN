"""Explicit SP layouts for interleaved H3 representation and tracker graphs."""

from __future__ import annotations

import torch

from . import distributed as sp


def gather_sequence(value, lengths):
    """SUM backward, with lengths captured by the existing gather operation."""
    return sp.sequence_all_gather(value, dim=1, sequence_lengths=tuple(lengths))


def exchange_heads(value, lengths, *, inverse=False):
    """Capture the layout for BOTH directions, independent of later R forwards."""
    if sp.get_sp_size() == 1:
        return value
    scatter, gather = (1, 2) if inverse else (2, 1)

    class Exchange(torch.autograd.Function):
        @staticmethod
        def forward(ctx, tensor):
            return sp._all_to_all_raw(tensor, scatter, gather, sequence_lengths=lengths)

        @staticmethod
        def backward(ctx, gradient):
            return sp._all_to_all_raw(gradient, gather, scatter, sequence_lengths=lengths)

    return Exchange.apply(value)


def slice_replicated(value, lengths):
    """Replicated trunk input: gather complementary gradients, then divide by SP.

    The final hidden gather has SUM backward. Dividing here keeps each full
    feature replica's gradient equal to the reference loss/SP gradient, while
    sharded block parameter gradients remain complementary for the SP SUM.
    """
    if sp.get_sp_size() == 1:
        return value
    rank, size = sp.get_sp_rank(), sp.get_sp_size()
    start, length = sum(lengths[:rank]), lengths[rank]

    class Slice(torch.autograd.Function):
        @staticmethod
        def forward(ctx, tensor):
            return tensor.narrow(1, start, length).contiguous()

        @staticmethod
        def backward(ctx, gradient):
            # Ordinary all-gather: this backward must NOT introduce another SUM.
            import torch.distributed as dist

            maximum = max(lengths)
            padded = gradient.new_zeros(gradient.shape[0], maximum, gradient.shape[2])
            padded[:, :length].copy_(gradient)
            pieces = [torch.empty_like(padded) for _ in lengths]
            dist.all_gather(pieces, padded.contiguous(), group=sp.get_sp_group())
            return (torch.cat([p[:, :n] for p, n in zip(pieces, lengths, strict=True)], 1) / size,)

    return Slice.apply(value)
