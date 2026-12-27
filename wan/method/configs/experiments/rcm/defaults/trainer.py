from hydra.core.config_store import ConfigStore
from third_party.imaginaire.lazy_config import LazyCall as L
from third_party.imaginaire.lazy_config import PLACEHOLDER, LazyDict
from third_party.imaginaire.trainer import ImaginaireTrainer
from method.training.trainer import VideoTrainer

TRAINER: LazyDict = L(ImaginaireTrainer)(config=PLACEHOLDER)
TRAINER_DISTILL: LazyDict = L(VideoTrainer)(config=PLACEHOLDER)


def register_trainer():
    cs = ConfigStore.instance()
    cs.store(group="trainer", package="trainer.type", name="standard", node=TRAINER)
    cs.store(group="trainer", package="trainer.type", name="distill", node=TRAINER_DISTILL)
