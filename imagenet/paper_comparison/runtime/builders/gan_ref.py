"""Build the DiT generator, frozen decoder and representation critics."""

from methods.common import Generator
from methods.gan_ref import GAN, RepresentationDiscriminator
from networks.representors import (
    MAERepresentor,
    ResNetRepresentor,
    SigLIP2Representor,
)
from networks.vaes.vavae import VAVAE

from .common import build_network, device_from_config, finish_build


def build_representation(cfg):
    params = dict(cfg)
    arch = params.pop("arch")
    if arch == "mae_b":
        return MAERepresentor(arch=arch, **params)
    if arch == "siglip2_b":
        return SigLIP2Representor(arch=arch, **params)
    if arch == "resnet18":
        return ResNetRepresentor(arch=arch, **params)
    raise ValueError(f"Unknown GAN representor arch={arch!r}")


def build_discriminators(params, device, num_classes):
    discriminators_cfg = params.get("discriminators")
    if discriminators_cfg is None:
        raise KeyError("method.params.discriminators is required")

    loss_mode = params["trainer"]["loss_mode"]
    discriminators = []
    for disc_cfg in discriminators_cfg:
        representor = build_representation(disc_cfg["representor"]).to(device)
        disc_params = dict(disc_cfg["params"])
        # Direct stop-gradient vector ablation uses the same tracker
        # backbone but asks it to emit a feature-shaped field.
        if loss_mode in ("field_vector_raw", "field_vector_full_payoff"):
            tracker_cfg = dict(disc_params.get("tracker", {}))
            tracker_cfg["output_mode"] = "field"
            disc_params["tracker"] = tracker_cfg
        discriminator = RepresentationDiscriminator(
            representor=representor,
            num_classes=num_classes,
            **disc_params,
        ).to(device)
        discriminators.append(discriminator)
    return discriminators


def build(cfg):
    params = cfg["method"]["params"]
    device = device_from_config(cfg)
    num_classes = cfg["data"]["num_classes"]
    backbone = build_network(cfg).to(device)
    discriminators = build_discriminators(params, device, num_classes)

    latent = cfg["latent"]
    if latent["decoder_type"] != "vavae":
        raise ValueError("The paper comparison requires VA-VAE")
    decoder = VAVAE(
        model_path=latent["decoder_path"], stat_path=latent["stat_path"],
        multiplier=latent.get("multiplier", 1.0),
    ).to(device)

    generator = Generator(backbone, decoder=decoder).to(device)
    model = GAN(
        generator=generator,
        discriminators=discriminators,
        gen_lr=params["trainer"]["gen_lr"],
        discriminator_lr=params["trainer"]["discriminator_lr"],
        ema_decay=params["trainer"]["ema_decay"],
        t_sampling=params["trainer"]["t_sampling"],
        noise_scale=params["trainer"].get("noise_scale", 1.0),
        gen_betas=params["trainer"].get("gen_betas", (0.9, 0.999)),
        discriminator_betas=params["trainer"].get("discriminator_betas", (0.9, 0.999)),
        grad_accum_steps=params["trainer"].get("grad_accum_steps", 1),
        critic_steps=params["trainer"].get("critic_steps", 1),
        loss_mode=params["trainer"]["loss_mode"],
        grad_penalty_norm=params["trainer"].get("grad_penalty_norm", "sum"),
        field_interpolation=params["trainer"].get("field_interpolation", "random"),
    ).to(device)
    return finish_build(model, cfg)
