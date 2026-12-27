"""TBSM：在表示空间中构造生成方向，并训练 tracker 预测该方向。

特征形状为 [B, N, D]：x_r 是真实样本，x_p 是当前生成样本，x_s 是由
另一份噪声生成的参考样本。scattering 用真实吸引与参考排斥构造方向；
tracker 学习这个方向，再与它混合，作为更新生成器的固定目标。
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from method.objectives.representation_factory import TrackedRepresentation

SCATTERING_EPS = 1e-6


def _normalized_gradient_objective(loss: torch.Tensor, weight: float) -> torch.Tensor:
    """前向保留原始 loss，反向乘以 weight / max(loss.detach(), 1e-8)。

    分母停止梯度，因此该目标按当前 loss 数值缩放梯度；返回值仍便于记录。
    """
    detached = loss.detach()
    scale = loss.new_tensor(weight) / detached.clamp_min(1e-8)
    return detached + (loss - detached) * scale


class RepresentationScattering(TrackedRepresentation):
    """为一个 representor 配置 scattering 规则及对应的可训练 tracker。

    lam（intra_weight，即 lambda）控制参考样本的排斥权重，也决定 tracker
    采样位置的插值系数 alpha = U(0, 1) * (1 - lam)。rho（track_weight）
    决定混合方向：rho * tracker 预测 + (1 - rho) * scattering 方向。
    loss_weight 分别缩放两个目标的反向梯度，指标保留各自的原始 MSE。
    """

    def __init__(
        self,
        representor: nn.Module,
        intra_weight: float,
        track_weight: float,
        tracker: dict[str, Any],
        loss_weight: float = 1.0,
    ) -> None:
        super().__init__(representor, tracker=tracker, loss_weight=loss_weight)
        self.lam = float(intra_weight)
        self.rho = float(track_weight)

    def _normalize(self, x_r, *values):
        """逐 token 沿特征维归一化后乘 sqrt(D)，保留输入的梯度路径。"""
        scale = math.sqrt(x_r.shape[-1])
        return tuple(F.normalize(x, dim=-1) * scale for x in (x_r, *values))

    def compute_loss(
        self,
        x_r: torch.Tensor,
        x_p: torch.Tensor,
        x_s: torch.Tensor,
        text_emb: torch.Tensor,
        t: torch.Tensor,
        *,
        token_grid_shape: tuple[int, int, int],
        text_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """返回生成器目标、tracker 目标及两者的原始 MSE 指标。

        调用方提供无梯度的 x_r/x_s，以及保留生成器计算图的 x_p。
        方向构造和 tracker 输入使用 x_p.detach()；生成器的移动目标也
        整体 detach，使生成器目标与 tracker 目标分别更新各自的参数。
        lam 为 0 时不使用 x_s。
        """
        x_r, x_p, v_lambda = self._scattering_direction(x_r, x_p, x_s)
        v_mix, tracker_loss = self._tracked_direction(
            x_r=x_r,
            x_p=x_p,
            v_lambda=v_lambda,
            text_emb=text_emb,
            t=t,
            token_grid_shape=token_grid_shape,
            text_mask=text_mask,
            generator=generator,
        )

        # 将当前位置沿 v_mix 移动作为固定目标，仅左侧 x_p 接收生成器梯度。
        # Wan features and direct tracker predictions can both be BF16.
        # Reduce MSE in FP32; casts preserve the generator gradient path.
        generator_loss = F.mse_loss(x_p.float(), (x_p + v_mix).detach().float())
        return (
            _normalized_gradient_objective(generator_loss, self.loss_weight),
            _normalized_gradient_objective(tracker_loss, self.loss_weight),
            {
                "generator": generator_loss.detach(),
                "tracker": tracker_loss.detach(),
            },
        )

    def _scattering_direction(
        self, x_r: torch.Tensor, x_p: torch.Tensor, x_s: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """构造 v_lambda：指向真实样本的方向减去 lam 倍参考样本方向。

        lam=0、rho=1 使用真实位移，其他情况归一化整样本方向。
        特征本身始终逐 token 归一化。
        返回的 x_p 保留梯度，构造方向时截断它的梯度。
        """
        if self.lam > 0:
            x_r, x_p, x_s = self._normalize(x_r, x_p, x_s)
        else:
            x_r, x_p = self._normalize(x_r, x_p)

        predicted = x_p.detach()
        real_bearing = (x_r - predicted).flatten(1)
        scale = math.sqrt(x_p.shape[-1] * x_p.shape[-2])
        normalize_v = not (self.lam == 0.0 and self.rho == 1.0)
        if normalize_v:
            real_bearing = self._scaled_bearing(real_bearing, scale)
        if self.lam > 0:
            reference_bearing = (x_s - predicted).flatten(1)
            if normalize_v:
                reference_bearing = self._scaled_bearing(reference_bearing, scale)
            real_bearing = real_bearing - reference_bearing * self.lam
        v_lambda = real_bearing.view_as(x_p)
        return x_r, x_p, v_lambda

    @staticmethod
    def _scaled_bearing(offset: torch.Tensor, scale: float) -> torch.Tensor:
        """按每个样本的位移长度归一化后乘 scale；epsilon 稳定近零位移。"""
        radius = torch.linalg.vector_norm(offset, dim=-1, keepdim=True)
        return offset / (radius + SCATTERING_EPS) * scale

    def _tracked_direction(
        self,
        x_r: torch.Tensor,
        x_p: torch.Tensor,
        v_lambda: torch.Tensor,
        text_emb: torch.Tensor,
        t: torch.Tensor,
        token_grid_shape: tuple[int, int, int],
        text_mask: torch.Tensor | None,
        generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """用随机 alpha 混合真实与固定生成特征，训练 tracker 拟合 v_lambda。

        tracker 的监督与生成器引导共用这次插值查询。generator 控制
        插值采样的随机数序列。
        """
        alpha = torch.rand(
            x_p.shape[0], 1, 1, device=x_p.device, generator=generator
        ) * (1 - self.lam)
        x_tilde = alpha * x_r + (1 - alpha) * x_p.detach()
        v_trk = self._tracker_prediction(
            text_emb, x_tilde, t, text_mask, token_grid_shape
        )
        mixed = v_trk * self.rho + v_lambda * (1 - self.rho)
        # CUDA MSE backward rejects mixed bf16/fp32 inputs. The casts remain
        # differentiable to tracker parameters.
        tracker_loss = F.mse_loss(v_trk.float(), v_lambda.float())
        return mixed, tracker_loss

    def _tracker_prediction(
        self,
        text_emb: torch.Tensor,
        x_tilde: torch.Tensor,
        t: torch.Tensor,
        text_mask: torch.Tensor | None,
        token_grid_shape: tuple[int, int, int],
    ) -> torch.Tensor:
        """取得 tracker 直接预测的方向向量。"""
        return self.tracker(
            text_emb,
            x_tilde,
            t,
            text_mask,
            token_grid_shape=token_grid_shape,
        )
