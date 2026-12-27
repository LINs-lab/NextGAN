"""NextGAN2 vector regression and simultaneous full-payoff generator update."""

import torch
from ._gan_base import GANBase, _field_regression_loss, _generator_critic


class NextGAN2(GANBase):
    """The last critic round uses the paper's simultaneous gradient interface."""

    simultaneous_update = True

    def _validate_critic_configuration(self, critics):
        for matcher in critics:
            if getattr(matcher.critic, "output_mode", None) != "field":
                raise ValueError("NextGAN2 requires critic output_mode='field'")

    def _critic_loss(self, features, labels, time):
        loss = features[0][0].new_tensor(0.0)
        logs = {}
        real_feat = features[0][0]
        # One coefficient per sample, shared across representation heads and D/G.
        alpha = torch.rand(
            real_feat.shape[0], 1, 1,
            device=real_feat.device, dtype=real_feat.dtype,
        )
        for index, (matcher, (real_feat, fake_feat)) in enumerate(
            zip(self.matchers, features)
        ):
            query = (alpha * real_feat + (1.0 - alpha) * fake_feat.detach()).detach()
            displacement = real_feat - fake_feat.detach()
            field = matcher.critic(labels, query, time)
            field_loss, residual = _field_regression_loss(field, displacement)
            loss = loss + field_loss * matcher.loss_weight
            suffix = f"_{index}" if len(features) > 1 else ""
            logs[f"field_mse{suffix}"] = field_loss.detach()
            logs[f"field_rms{suffix}"] = field.detach().square().mean().sqrt()
            logs[f"field_target_rms{suffix}"] = (
                displacement.detach().square().mean().sqrt()
            )
            logs[f"field_residual_rms{suffix}"] = (
                residual.detach().square().mean().sqrt()
            )
        return loss, logs, alpha

    def _generator_loss(self, features, labels, time, alpha):
        loss = features[0][0].new_tensor(0.0)
        for matcher, (real_feat, fake_feat) in zip(self.matchers, features):
            query = alpha * real_feat.detach() + (1.0 - alpha) * fake_feat
            displacement = real_feat.detach() - fake_feat
            field = _generator_critic(matcher)(labels, query, time)
            if field.shape != displacement.shape:
                raise ValueError("Vector witness must match feature shape")
            payoff = (
                (field * displacement - 0.5 * field.square()).flatten(1).sum(1).mean()
            )
            loss = loss + payoff * matcher.loss_weight
        return loss
