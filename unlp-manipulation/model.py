"""Joint Multi-Task Architecture for UNLP 2025 Manipulation Classification & Span Tagging.

Supports `microsoft/mdeberta-v3-base` (fast default) and `FacebookAI/xlm-roberta-large`.
Architecture:
  - Shared Transformer encoder with WeightedLayerPooling over the last 4 layers
  - Head A (10-class Manipulation Techniques):
      AttentionPooling + MeanPooling -> Multi-Sample Dropout (5x) -> 10 logits
      Loss: Asymmetric Loss (ASL) OR Class-Balanced Focal BCE with capped pos_weight
  - Auxiliary Binary Head (`manipulative` post indicator) to regularize shared encoder
  - Head B (Span Identification):
      Multi-Sample Dropout -> BIO 3-class (O / B-MANIP / I-MANIP) OR binary token head
      Marginal manipulation prob: P(manip) = 1 - P(O) = P(B) + P(I) (BIO) or sigmoid (binary)
  - Optional Phase-2 Teacher Distillation Loss (KL / soft-target BCE from Lapa-12B or Gemma-3-12B)
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from metrics import NUM_TECHNIQUES


class WeightedLayerPooling(nn.Module):
    """Learned softmax weighted sum of the last `num_layers` encoder hidden states."""

    def __init__(self, num_layers: int = 4) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))

    def forward(self, hidden_states: tuple[torch.Tensor, ...]) -> torch.Tensor:
        selected = torch.stack(hidden_states[-self.num_layers :], dim=0)  # (L, B, T, H)
        weights = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        return (selected * weights).sum(dim=0)


class AttentionPooling(nn.Module):
    """Additive attention pooling over non-padding tokens."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        scores = self.proj(hidden).squeeze(-1)  # (B, T)
        scores = scores.masked_fill(attention_mask == 0, -1e4)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # (B, T, 1)
        return (hidden * weights).sum(dim=1)


class AsymmetricLoss(nn.Module):
    """Asymmetric Loss for imbalanced multi-label classification (Ridnik et al., 2021)."""

    def __init__(
        self,
        gamma_neg: float = 3.0,
        gamma_pos: float = 0.0,
        clip: float = 0.05,
        pos_weight: Optional[torch.Tensor] = None,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        xs_pos = probs
        xs_neg = 1.0 - probs
        if self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = targets * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=self.eps))

        if self.pos_weight is not None:
            los_pos = los_pos * self.pos_weight.to(logits.device)

        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt0 = xs_pos * targets
            pt1 = xs_neg * (1.0 - targets)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            one_sided_w = torch.pow(1.0 - pt, one_sided_gamma)
            loss = -(los_pos + los_neg) * one_sided_w
        else:
            loss = -(los_pos + los_neg)

        return loss.mean()


class ClassBalancedFocalBCELoss(nn.Module):
    """Class-balanced BCE with capped pos_weight, focal modulation, and label smoothing."""

    def __init__(
        self,
        pos_weight: Optional[torch.Tensor] = None,
        gamma: float = 1.5,
        label_smoothing: float = 0.02,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.label_smoothing > 0:
            targets_smooth = targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        else:
            targets_smooth = targets

        pw = self.pos_weight.to(logits.device) if self.pos_weight is not None else None
        bce = F.binary_cross_entropy_with_logits(
            logits, targets_smooth, pos_weight=pw, reduction="none"
        )
        if self.gamma > 0:
            probs = torch.sigmoid(logits)
            p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
            bce = bce * ((1.0 - p_t).clamp(min=1e-6) ** self.gamma)
        return bce.mean()


class UNLPJointModel(nn.Module):
    """Joint multi-task Transformer for UNLP 2025 technique classification + span tagging."""

    def __init__(
        self,
        model_name: str = "microsoft/mdeberta-v3-base",
        num_techniques: int = NUM_TECHNIQUES,
        span_head_type: str = "bio",
        loss_type: str = "asl",
        pos_weight: Optional[torch.Tensor] = None,
        span_loss_weight: float = 1.0,
        aux_manip_weight: float = 0.25,
        dropout: float = 0.15,
        num_msd: int = 5,
        pool_layers: int = 4,
        span_pos_weight: float = 2.0,
        distill_alpha: float = 0.0,
        distill_temp: float = 2.0,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.span_head_type = span_head_type
        self.span_loss_weight = span_loss_weight
        self.aux_manip_weight = aux_manip_weight
        self.distill_alpha = distill_alpha
        self.distill_temp = distill_temp

        config = AutoConfig.from_pretrained(model_name)
        config.output_hidden_states = True
        self.encoder = AutoModel.from_pretrained(model_name, config=config)
        if gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()

        h = config.hidden_size
        self.layer_pool = WeightedLayerPooling(num_layers=min(pool_layers, config.num_hidden_layers))
        self.attn_pool = AttentionPooling(h)
        self.cls_norm = nn.LayerNorm(h * 2)
        self.span_norm = nn.LayerNorm(h)

        self.msd_dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(num_msd)])
        self.tech_head = nn.Sequential(
            nn.Linear(h * 2, h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h, num_techniques),
        )
        self.manip_head = nn.Linear(h * 2, 1)

        span_out_dim = 3 if span_head_type == "bio" else 1
        self.span_head = nn.Sequential(
            nn.Linear(h, h // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h // 2, span_out_dim),
        )

        if loss_type == "asl":
            self.cls_loss_fn: nn.Module = AsymmetricLoss(
                gamma_neg=3.0, gamma_pos=0.0, clip=0.05, pos_weight=pos_weight
            )
        else:
            self.cls_loss_fn = ClassBalancedFocalBCELoss(
                pos_weight=pos_weight, gamma=1.5, label_smoothing=0.02
            )

        self.register_buffer(
            "bio_class_weights",
            torch.tensor([1.0, span_pos_weight, span_pos_weight], dtype=torch.float32),
        )
        self.span_pos_weight_scalar = span_pos_weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        tech_labels: Optional[torch.Tensor] = None,
        manip_labels: Optional[torch.Tensor] = None,
        span_bio_labels: Optional[torch.Tensor] = None,
        span_bin_labels: Optional[torch.Tensor] = None,
        teacher_tech_probs: Optional[torch.Tensor] = None,
        teacher_span_probs: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq_hidden = self.layer_pool(outputs.hidden_states)  # (B, T, H)

        # Sequence pooling: concat(AttentionPool, MaskedMeanPool)
        mask_f = attention_mask.unsqueeze(-1).float()
        mean_pool = (seq_hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-6)
        attn_pool = self.attn_pool(seq_hidden, attention_mask)
        pooled = self.cls_norm(torch.cat([attn_pool, mean_pool], dim=-1))  # (B, 2H)

        # Multi-sample dropout classification + auxiliary binary head
        tech_logits = torch.stack([self.tech_head(d(pooled)) for d in self.msd_dropouts], dim=0).mean(dim=0)
        manip_logits = torch.stack([self.manip_head(d(pooled)) for d in self.msd_dropouts], dim=0).mean(dim=0).squeeze(-1)

        # Token-level span head
        span_hidden = self.span_norm(seq_hidden)
        span_logits = torch.stack([self.span_head(d(span_hidden)) for d in self.msd_dropouts], dim=0).mean(dim=0)

        res: dict[str, Any] = {
            "tech_logits": tech_logits,
            "manip_logits": manip_logits,
            "span_logits": span_logits,
        }

        total_loss = None
        if tech_labels is not None:
            cls_loss = self.cls_loss_fn(tech_logits, tech_labels.float())
            if teacher_tech_probs is not None and self.distill_alpha > 0:
                t = self.distill_temp
                kd_cls = F.binary_cross_entropy_with_logits(
                    tech_logits / t, teacher_tech_probs.float().clamp(1e-5, 1.0 - 1e-5)
                ) * (t * t)
                cls_loss = (1.0 - self.distill_alpha) * cls_loss + self.distill_alpha * kd_cls
            res["cls_loss"] = cls_loss
            total_loss = cls_loss

        if manip_labels is not None and self.aux_manip_weight > 0:
            aux_loss = F.binary_cross_entropy_with_logits(manip_logits, manip_labels.float())
            res["aux_loss"] = aux_loss
            total_loss = aux_loss * self.aux_manip_weight if total_loss is None else total_loss + aux_loss * self.aux_manip_weight

        if self.span_head_type == "bio" and span_bio_labels is not None:
            span_loss = F.cross_entropy(
                span_logits.view(-1, 3),
                span_bio_labels.view(-1),
                weight=self.bio_class_weights.to(span_logits.device),
                ignore_index=-100,
            )
            if teacher_span_probs is not None and self.distill_alpha > 0:
                valid_m = (span_bio_labels != -100).float()
                stud_manip_prob = 1.0 - torch.softmax(span_logits, dim=-1)[..., 0]
                kd_span = (
                    F.binary_cross_entropy(
                        stud_manip_prob.clamp(1e-5, 1.0 - 1e-5),
                        teacher_span_probs.float().clamp(1e-5, 1.0 - 1e-5),
                        reduction="none",
                    )
                    * valid_m
                ).sum() / valid_m.sum().clamp(min=1.0)
                span_loss = (1.0 - self.distill_alpha) * span_loss + self.distill_alpha * kd_span
            res["span_loss"] = span_loss
            total_loss = span_loss * self.span_loss_weight if total_loss is None else total_loss + span_loss * self.span_loss_weight

        elif self.span_head_type == "binary" and span_bin_labels is not None:
            valid_m = (span_bin_labels != -100).float()
            safe_targets = span_bin_labels.clamp(min=0).float()
            pw = torch.tensor(self.span_pos_weight_scalar, device=span_logits.device)
            raw_bce = F.binary_cross_entropy_with_logits(
                span_logits.squeeze(-1), safe_targets, pos_weight=pw, reduction="none"
            )
            span_loss = (raw_bce * valid_m).sum() / valid_m.sum().clamp(min=1.0)
            if teacher_span_probs is not None and self.distill_alpha > 0:
                kd_span = (
                    F.binary_cross_entropy_with_logits(
                        span_logits.squeeze(-1) / self.distill_temp,
                        teacher_span_probs.float().clamp(1e-5, 1.0 - 1e-5),
                        reduction="none",
                    )
                    * valid_m
                ).sum() / valid_m.sum().clamp(min=1.0) * (self.distill_temp ** 2)
                span_loss = (1.0 - self.distill_alpha) * span_loss + self.distill_alpha * kd_span
            res["span_loss"] = span_loss
            total_loss = span_loss * self.span_loss_weight if total_loss is None else total_loss + span_loss * self.span_loss_weight

        if total_loss is not None:
            res["loss"] = total_loss
        return res

    @torch.no_grad()
    def extract_span_probs(self, span_logits: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Convert span head logits into `(P(manip), optional P(B-MANIP))` per token."""
        if self.span_head_type == "bio":
            probs = torch.softmax(span_logits, dim=-1)  # (B, T, 3)
            manip_prob = 1.0 - probs[..., 0]  # P(B) + P(I)
            b_prob = probs[..., 1]
            return manip_prob, b_prob
        return torch.sigmoid(span_logits.squeeze(-1)), None
