"""Public training algorithms."""

from .tbsm import RepresentationScattering, TBSM
from .logistic_gan import LogisticGAN
from .nextgan import NextGAN
from .nextgan2 import NextGAN2

__all__ = ["TBSM", "LogisticGAN", "NextGAN", "NextGAN2", "RepresentationScattering"]
