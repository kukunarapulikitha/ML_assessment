from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForSequenceClassification


@dataclass(frozen=True)
class ModelConfig:
    pretrained_name: str
    num_labels: int = 2
    dropout: float = 0.2
    freeze_encoder: bool = False


def build_model(cfg: ModelConfig) -> nn.Module:
    """
    Build a DistilBERT (or any HF encoder) classifier.
    Uses HF's AutoModelForSequenceClassification for correctness + simplicity.
    """
    hf_config = AutoConfig.from_pretrained(cfg.pretrained_name, num_labels=cfg.num_labels)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.pretrained_name, config=hf_config)

    # Override classifier dropout if present (DistilBERT has model.dropout)
    if hasattr(model, "dropout") and isinstance(model.dropout, nn.Dropout):
        model.dropout.p = cfg.dropout

    if cfg.freeze_encoder:
        freeze_encoder(model)

    return model


def freeze_encoder(model: nn.Module) -> None:
    """
    Freeze base encoder weights, train only the classification head.
    Works for DistilBERT and most HF models that expose base_model.
    """
    base = getattr(model, "base_model", None)
    if base is None:
        # fallback: common attribute name for distilbert is model.distilbert
        base = getattr(model, "distilbert", None)

    if base is None:
        raise ValueError("Could not locate base encoder on the model to freeze.")

    for p in base.parameters():
        p.requires_grad = False


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
