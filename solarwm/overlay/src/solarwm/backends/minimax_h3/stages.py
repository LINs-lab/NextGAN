"""H3 generation capabilities shared by DMD and NextGAN post-training."""

SGF_STAGES = frozenset({"stage2", "stage2_nextgan"})


def is_sgf_stage(stage: str) -> bool:
    return stage in SGF_STAGES
