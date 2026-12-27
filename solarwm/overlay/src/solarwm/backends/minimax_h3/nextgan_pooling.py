"""Pool complete video bins on their owner before gathering R features."""

from __future__ import annotations

import numpy as np
import torch

from . import distributed as sp
from .nextgan_parallel import gather_sequence


class H3FeaturePool:
    """Exchange only boundary-bin rows, then gather FP32 pooled video tokens.

    Each bin is owned by the rank containing its first patch. This preserves
    complete-bin means even when an uneven packed shard cuts a spatial bin.
    The boundary gather stays connected on EVERY rank, including ranks that
    use none of its values, so its SUM backward cannot skip a collective.
    """

    def __init__(self, layout, spatial_pool, *, device):
        from .nextgan_features import pool_video_features

        self.layout = layout.to(device)
        self.spatial_pool = tuple(spatial_pool)
        self.metadata = pool_video_features(
            self.layout.position_ids.unsqueeze(0), self.layout, spatial_pool
        ).metadata
        self.size, self.rank = sp.get_sp_size(), sp.get_sp_rank()
        total = layout.sequence_length
        bounds = [
            sp.contiguous_packed_bounds(total, sp_size=self.size, sp_rank=i)
            for i in range(self.size)
        ]
        self.start, self.stop = bounds[self.rank]
        self.packed_lengths = tuple(stop - start for start, stop in bounds)
        h, w = layout.latent_height // 2, layout.latent_width // 2
        ph, pw = spatial_pool
        if h % ph or w % pw:
            raise ValueError("feature pool must divide the spatial patch grid")
        indices = np.asarray(layout.target_video_indices)
        frames = len(indices) // (h * w)
        bins = indices.reshape(frames, h // ph, ph, w // pw, pw).transpose(0, 1, 3, 2, 4)
        bins = bins.reshape(-1, ph * pw)
        stops = np.asarray([stop for _, stop in bounds])
        row_owners = np.searchsorted(stops, bins, side="right")
        owners = row_owners[:, 0]
        self.pooled_lengths = tuple(int((owners == i).sum()) for i in range(self.size))
        # Bin order is monotone in its first row, so rank concatenation restores
        # the exact frame/height/width ordering of the reference pooling path.
        if np.any(owners[1:] < owners[:-1]):
            raise ValueError("video pooling owners are not in packed sequence order")
        boundary = np.unique(bins[np.any(row_owners != owners[:, None], axis=1)])
        self.boundary_lengths = tuple(
            int(((boundary >= start) & (boundary < stop)).sum()) for start, stop in bounds
        )
        local_boundary = boundary[(boundary >= self.start) & (boundary < self.stop)] - self.start
        owned = bins[owners == self.rank].reshape(-1)
        local = (owned >= self.start) & (owned < self.stop)

        def tensor(value):
            return torch.as_tensor(value, dtype=torch.long, device=device)

        self.boundary_rows = tensor(local_boundary)
        self.local_slots = tensor(np.flatnonzero(local))
        self.local_rows = tensor(owned[local] - self.start)
        self.remote_slots = tensor(np.flatnonzero(~local))
        self.remote_rows = tensor(np.searchsorted(boundary, owned[~local]))
        self.bin_area = ph * pw
        self.has_boundary = bool(len(boundary))

    def __call__(self, packed):
        from .nextgan_features import pool_video_features

        if (sp.get_sp_size(), sp.get_sp_rank()) != (self.size, self.rank):
            raise RuntimeError("R feature pooling SP topology changed")
        if packed.shape[1] != self.stop - self.start:
            raise ValueError("R feature rows differ from their packed SP shard")
        if self.size == 1:
            return pool_video_features(packed, self.layout, self.spatial_pool).tokens
        batch, _, channels = packed.shape
        count = self.pooled_lengths[self.rank]
        values = packed.new_empty(batch, count * self.bin_area, channels)
        values = values.index_copy(1, self.local_slots, packed.index_select(1, self.local_rows))
        if self.has_boundary:
            boundary = gather_sequence(
                packed.index_select(1, self.boundary_rows), self.boundary_lengths
            )
            # Execute even for empty remote slots: every rank must retain the
            # boundary gather's autograd edge and participate in its backward.
            values = values.index_copy(
                1, self.remote_slots, boundary.index_select(1, self.remote_rows)
            )
        pooled = values.float().reshape(batch, count, self.bin_area, channels).mean(2)
        return gather_sequence(pooled, self.pooled_lengths)
