"""BiGRU CTC recognition head for 2D encoder features."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .charset import BLANK_INDEX, VOCAB_SIZE, minimum_ctc_timesteps


class CTCRecognitionHead(nn.Module):
    """Recognize left-to-right CTC posteriors from ``[B, C, H, W]`` features.

    The module retains the CTC time axis in batch-first form ``[B, T, V]`` for
    downstream soft conditioning.  Only the internal loss conversion uses
    PyTorch's ``[T, B, V]`` convention.
    """

    def __init__(
        self,
        input_channels: int = 256,
        hidden_size: int = 256,
        num_layers: int = 2,
        vocab_size: int = VOCAB_SIZE,
        blank_index: int = BLANK_INDEX,
        dropout: float = 0.1,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if input_channels <= 0 or hidden_size <= 0 or num_layers <= 0:
            raise ValueError("input_channels, hidden_size, and num_layers must be positive.")
        if vocab_size != VOCAB_SIZE or blank_index != BLANK_INDEX:
            raise ValueError(
                f"This MVP fixes vocab_size={VOCAB_SIZE} and blank_index={BLANK_INDEX}; "
                f"got vocab_size={vocab_size}, blank_index={blank_index}."
            )
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}.")

        self.input_channels = int(input_channels)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.vocab_size = int(vocab_size)
        self.blank_index = int(blank_index)
        self.temperature = float(temperature)
        self.gru = nn.GRU(
            input_size=self.input_channels,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=float(dropout) if self.num_layers > 1 else 0.0,
        )
        self.classifier = nn.Linear(self.hidden_size * 2, self.vocab_size)

    def _validate_ctc_targets(
        self,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
        input_lengths: torch.Tensor,
    ) -> None:
        batch = int(input_lengths.numel())
        if targets.ndim != 1:
            raise ValueError(f"CTC targets must be flattened [sum(L)], got {tuple(targets.shape)}.")
        if target_lengths.shape != (batch,):
            raise ValueError(
                f"target_lengths must have shape [{batch}], got {tuple(target_lengths.shape)}."
            )
        if torch.any(target_lengths < 0):
            raise ValueError(f"target_lengths must be non-negative, got {target_lengths.tolist()}.")
        if int(target_lengths.sum().item()) != int(targets.numel()):
            raise ValueError(
                "Flattened target count does not equal sum(target_lengths): "
                f"{targets.numel()} vs {int(target_lengths.sum().item())}."
            )
        if torch.any(targets < 0) or torch.any(targets >= self.vocab_size):
            raise ValueError("CTC targets contain indices outside the vocabulary.")
        if torch.any(targets == self.blank_index):
            raise ValueError("CTC targets must not contain the blank index.")
        if torch.any(input_lengths < 0):
            raise ValueError(f"input_lengths must be non-negative, got {input_lengths.tolist()}.")

        offset = 0
        for sample_index, (target_length, input_length) in enumerate(
            zip(target_lengths.detach().cpu().tolist(), input_lengths.detach().cpu().tolist())
        ):
            target = targets[offset : offset + int(target_length)]
            required = minimum_ctc_timesteps(target)
            if required > int(input_length):
                raise ValueError(
                    "CTC alignment is impossible for sample "
                    f"{sample_index}: target_length={target_length}, "
                    f"minimum_required_timesteps={required}, input_length={input_length}."
                )
            offset += int(target_length)

    def forward(
        self,
        feature_2d: torch.Tensor,
        targets: torch.Tensor | None = None,
        target_lengths: torch.Tensor | None = None,
        input_lengths: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if feature_2d.ndim != 4:
            raise ValueError(
                "CTCRecognitionHead expects feature_2d [B, C, H, W], got "
                f"{tuple(feature_2d.shape)}."
            )
        batch, channels, _height, time_steps = feature_2d.shape
        if channels != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} feature channels, got {channels}; "
                f"feature shape={tuple(feature_2d.shape)}."
            )
        if (targets is None) != (target_lengths is None):
            raise ValueError("targets and target_lengths must be both provided or both omitted.")

        # [B, C, H, T] -> [B, T, C], retaining left-to-right CTC order.
        sequence_input = feature_2d.mean(dim=2).transpose(1, 2).contiguous()
        sequence_feature, _ = self.gru(sequence_input)  # [B, T, 2 * hidden_size]
        logits = self.classifier(sequence_feature)  # [B, T, V]
        posterior = F.softmax(logits.float() / self.temperature, dim=-1)
        entropy = -(posterior * posterior.clamp_min(torch.finfo(posterior.dtype).eps).log()).sum(dim=-1)
        entropy = entropy / float(torch.log(torch.tensor(float(self.vocab_size))).item())

        if input_lengths is None:
            resolved_input_lengths = torch.full(
                (batch,), time_steps, dtype=torch.long, device=feature_2d.device
            )
        else:
            resolved_input_lengths = torch.as_tensor(
                input_lengths, dtype=torch.long, device=feature_2d.device
            )
            if resolved_input_lengths.shape != (batch,):
                raise ValueError(
                    f"input_lengths must have shape [{batch}], got {tuple(resolved_input_lengths.shape)}."
                )
            if torch.any(resolved_input_lengths > time_steps):
                raise ValueError(
                    f"input_lengths cannot exceed time dimension T={time_steps}: "
                    f"{resolved_input_lengths.tolist()}."
                )

        ctc_loss: torch.Tensor | None = None
        resolved_target_lengths: torch.Tensor | None = None
        if targets is not None and target_lengths is not None:
            targets = torch.as_tensor(targets, dtype=torch.long, device=feature_2d.device)
            resolved_target_lengths = torch.as_tensor(
                target_lengths, dtype=torch.long, device=feature_2d.device
            )
            self._validate_ctc_targets(targets, resolved_target_lengths, resolved_input_lengths)
            # CTC is deliberately evaluated in float32 even under autocast.
            log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1).contiguous()
            ctc_loss = F.ctc_loss(
                log_probs,
                targets,
                resolved_input_lengths,
                resolved_target_lengths,
                blank=self.blank_index,
                reduction="mean",
                zero_infinity=True,
            )

        return {
            "logits": logits,
            "posterior": posterior,
            "sequence_feature": sequence_feature,
            "entropy": entropy,
            "ctc_loss": ctc_loss,
            "input_lengths": resolved_input_lengths,
            "target_lengths": resolved_target_lengths,
        }
