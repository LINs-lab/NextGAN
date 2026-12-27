"""SolarWM SP execution of the unchanged, namespaced NextGAN2 vector tracker."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from . import distributed as sp
from ._nextgan.nextgan.tracker import _JointBlock
from ._nextgan.nextgan2.tracker import JointVectorTracker
from .nextgan_parallel import exchange_heads, gather_sequence, slice_replicated


class H3TrackerBlock(_JointBlock):
    def __init__(self, original, *, first, last):
        # Rehouse the exact canonical children: no reinitialization, RNG draws,
        # parameter copies or changes to parameter/SN/checkpoint key names.
        torch.nn.Module.__init__(self)
        for name in ("norm1", "qkv", "attention_out", "norm2", "mlp"):
            setattr(self, name, getattr(original, name))
        self.heads, self.head_dim = original.heads, original.head_dim
        self.attention_backend = original.attention_backend
        self.first, self.last, self.sequence_parallel = first, last, True

    def forward(self, hidden, valid):
        size = sp.get_sp_size()
        if not self.sequence_parallel or size == 1:
            return super().forward(hidden, valid)
        if self.heads % size:
            raise ValueError("NextGAN tracker heads must be divisible by SP size")
        batch, total = valid.shape
        bounds = [sp.contiguous_packed_bounds(total, sp_size=size, sp_rank=i) for i in range(size)]
        lengths = tuple(stop - start for start, stop in bounds)
        start, stop = bounds[sp.get_sp_rank()]
        if self.first:
            hidden = slice_replicated(hidden, lengths)
        local_valid = valid[:, start:stop]
        width = hidden.shape[-1]
        qkv = self.qkv(self.norm1(hidden)).reshape(
            batch, stop - start, 3, self.heads, self.head_dim
        )
        query, key, value = (
            exchange_heads(tensor, lengths).transpose(1, 2) for tensor in qkv.unbind(2)
        )
        mask = None if bool(valid.all()) else valid[:, None, None, :]
        if self.attention_backend == "efficient_sdpa":
            if query.is_cuda:
                from torch.nn.attention import SDPBackend, sdpa_kernel

                if mask is not None:
                    padding = (-total) % 8
                    if padding:
                        query, key, value = (
                            F.pad(x, (0, 0, 0, padding)) for x in (query, key, value)
                        )
                    key_valid = F.pad(valid, (0, padding), value=False)
                    mask = query.new_zeros(batch, 1, 1, total + padding)
                    mask.masked_fill_(~key_valid[:, None, None, :], -torch.inf)
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    attended = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
                attended = attended[..., :total, :]
            else:
                attended = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        else:
            logits = (query @ key.transpose(-2, -1)) / self.head_dim**0.5
            logits = logits.masked_fill(~valid[:, None, None, :], -torch.inf)
            attended = logits.softmax(-1) @ value
        attended = exchange_heads(attended.transpose(1, 2), lengths, inverse=True)
        hidden = hidden + self.attention_out(attended.reshape(batch, stop - start, width))
        hidden = hidden + self.mlp(self.norm2(hidden))
        hidden = torch.where(local_valid.unsqueeze(-1), hidden, torch.zeros_like(hidden))
        return gather_sequence(hidden, lengths) if self.last else hidden


class H3NextGANTracker(JointVectorTracker):
    def __init__(self, *args, sequence_parallel=True, **kwargs):
        super().__init__(*args, **kwargs)
        for index, block in enumerate(self.blocks):
            self.blocks[index] = H3TrackerBlock(
                block, first=index == 0, last=index == len(self.blocks) - 1
            )
        self.set_sequence_parallel(sequence_parallel)

    def set_sequence_parallel(self, enabled):
        if type(enabled) is not bool:
            raise TypeError("tracker sequence_parallel must be boolean")
        for block in self.blocks:
            block.sequence_parallel = enabled
