import glob
from collections.abc import Iterable, Iterator

import torch
import webdataset as wds
from torch.utils.data import DataLoader


def _split_by_data_parallel_group(src: Iterable[str]) -> Iterator[str]:
    """Shard data across DP groups, keeping all CP ranks on the same samples."""
    try:
        from megatron.core import parallel_state

        if parallel_state.is_initialized():
            rank = parallel_state.get_data_parallel_rank(with_context_parallel=False)
            world_size = parallel_state.get_data_parallel_world_size(with_context_parallel=False)
        else:
            raise RuntimeError("model parallel state is not initialized")
    except (ImportError, RuntimeError):
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1

    for index, item in enumerate(src):
        if index % world_size == rank:
            yield item


def dict_collation_fn(samples):
    if not samples:
        return {}

    keys = samples[0].keys()
    batched_dict = {key: [] for key in keys}

    for sample in samples:
        for key in keys:
            batched_dict[key].append(sample[key])

    for key in keys:
        if isinstance(batched_dict[key][0], torch.Tensor):
            batched_dict[key] = torch.stack(batched_dict[key])

    return batched_dict


def create_dataloader(
    tar_path_pattern,  # e.g., "/path/to/dataset/shard_*.tar"
    batch_size,
    num_workers=8,
    shuffle_buffer=1000,
    prefetch_factor=2,
    exclude_path_patterns=(),
    shuffle_shards=True,
    shuffle_samples=True,
    sample_transform=None,
):
    shards = glob.glob(tar_path_pattern)
    excluded = {
        path for pattern in exclude_path_patterns for path in glob.glob(pattern)
    }
    shards = sorted(path for path in shards if path not in excluded)
    if not shards:
        raise FileNotFoundError(f"No files found with pattern '{tar_path_pattern}'")

    stages = [wds.SimpleShardList(shards)]
    if shuffle_shards:
        stages.append(wds.shuffle(1000))
    stages.extend(
        [
            _split_by_data_parallel_group,
            wds.split_by_worker,
            wds.tarfile_to_samples(),
        ]
    )
    if shuffle_samples:
        stages.append(wds.shuffle(shuffle_buffer))
    stages.extend(
        [
            wds.decode(wds.handle_extension("pt", wds.torch_loads)),
            wds.rename(
                latents="latent.pt",
                t5_text_embeddings="embed.pt",
                prompts="prompt.txt",
            ),
        ]
    )
    if sample_transform is not None:
        stages.append(wds.map(sample_transform))
    stages.extend(
        [
            wds.batched(
                batch_size,
                partial=False,
                collation_fn=dict_collation_fn,
            ),
        ]
    )
    dataset = wds.DataPipeline(*stages)

    dataloader = DataLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=prefetch_factor,
        persistent_workers=num_workers > 0,
    )

    return dataloader
