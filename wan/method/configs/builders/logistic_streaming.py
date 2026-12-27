"""Shared F81 Logistic GAN decoder-streaming builder.

Named representor experiments specialize this complete configuration."""

from method.configs.builders.adversarial import make_streaming_adversarial_config
from method.configs.builders.common import WAN_250K_DATASET_ROOT as DATASET_ROOT


def make_config():
    return make_streaming_adversarial_config(
        loss_mode="logistic",
        job_name="gan_logistic_f81_250k_480x832_2n16g_streaming_acc4-adversarial",
        dataset_root=DATASET_ROOT,
    )
