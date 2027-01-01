"""Shared transcript normalization, CTC encoding, and greedy decoding.

The benchmark protocol is the single source of truth for normalization.  CTC
uses ordinary characters at indices 0..35 and reserves index 36 for blank.
"""

from __future__ import annotations

import math
import string
import sys
from pathlib import Path
from typing import Sequence

import torch

# train_rm_phase0b.py is launched from external/GSDM, so its script directory
# rather than the repository root can be first on sys.path.  Locate the root
# only to import the canonical benchmark function; do not duplicate its regex.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.benchmark.protocol import normalize_text


CHARSET = string.digits + string.ascii_lowercase
CHAR_TO_INDEX = {char: index for index, char in enumerate(CHARSET)}
INDEX_TO_CHAR = {index: char for char, index in CHAR_TO_INDEX.items()}
BLANK_INDEX = len(CHARSET)
VOCAB_SIZE = BLANK_INDEX + 1


class TranscriptEncodingError(ValueError):
    """Raised when a manifest transcript cannot be represented by the CTC charset."""


def _validate_text_value(text: object) -> str:
    if text is None:
        raise TranscriptEncodingError("Transcript is None; expected a string or an empty string.")
    if isinstance(text, float) and math.isnan(text):
        raise TranscriptEncodingError("Transcript is NaN; expected a string or an empty string.")
    if not isinstance(text, str):
        raise TranscriptEncodingError(
            f"Transcript must be a string, got {type(text).__name__}: {text!r}."
        )
    return text


def normalize_for_ctc(text: object) -> str:
    """Apply the frozen benchmark normalization and convert to CTC lowercase."""
    raw = _validate_text_value(text)
    normalized = normalize_text(raw).lower()
    illegal = sorted(set(normalized).difference(CHAR_TO_INDEX))
    if illegal:
        raise TranscriptEncodingError(
            "Normalized transcript contains characters outside the fixed 0-9a-z charset: "
            f"{illegal!r}; raw={raw!r}, normalized={normalized!r}."
        )
    return normalized


def normalize_and_encode(text: object) -> torch.Tensor:
    """Encode one transcript as a variable-length, blank-free CTC target.

    Empty strings are valid and produce an empty ``torch.long`` tensor.  None,
    NaN, and non-string values are rejected rather than silently becoming words
    such as ``'none'`` or ``'nan'``.
    """
    normalized = normalize_for_ctc(text)
    return torch.tensor([CHAR_TO_INDEX[char] for char in normalized], dtype=torch.long)


def encode_batch(texts: Sequence[object]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return flattened CTC targets and per-sample target lengths.

    The returned targets have shape ``[sum(target_lengths)]`` and exclude the
    blank class.  Empty samples are retained via a zero in ``target_lengths``.
    """
    if isinstance(texts, (str, bytes)):
        raise TranscriptEncodingError("encode_batch expects a sequence of transcripts, not one string.")
    encoded = [normalize_and_encode(text) for text in texts]
    lengths = torch.tensor([item.numel() for item in encoded], dtype=torch.long)
    targets = (
        torch.cat(encoded, dim=0)
        if encoded and int(lengths.sum().item()) > 0
        else torch.empty(0, dtype=torch.long)
    )
    return targets, lengths


def minimum_ctc_timesteps(target: torch.Tensor) -> int:
    """Minimum CTC frames needed for one target, including repeated symbols."""
    if target.ndim != 1:
        raise ValueError(f"Expected a 1D target tensor, got shape {tuple(target.shape)}.")
    if target.numel() == 0:
        return 0
    repeated_neighbors = int((target[1:] == target[:-1]).sum().item())
    return int(target.numel()) + repeated_neighbors


def greedy_decode(
    logits_or_posterior: torch.Tensor,
    input_lengths: torch.Tensor | Sequence[int] | None = None,
) -> list[str]:
    """Greedily decode batch-first CTC scores with blank/removal collapse.

    Args:
        logits_or_posterior: scores with shape ``[B, T, 37]``.  Both logits and
            probabilities are valid because greedy decoding only uses argmax.
        input_lengths: optional valid frame counts with shape ``[B]``.
    """
    if logits_or_posterior.ndim != 3:
        raise ValueError(
            "greedy_decode expects batch-first [B, T, V] scores, got "
            f"{tuple(logits_or_posterior.shape)}."
        )
    batch, time_steps, vocab_size = logits_or_posterior.shape
    if vocab_size != VOCAB_SIZE:
        raise ValueError(f"Expected vocab size {VOCAB_SIZE}, got {vocab_size}.")
    if input_lengths is None:
        lengths = torch.full((batch,), time_steps, dtype=torch.long, device=logits_or_posterior.device)
    else:
        lengths = torch.as_tensor(input_lengths, dtype=torch.long, device=logits_or_posterior.device)
        if lengths.shape != (batch,):
            raise ValueError(f"input_lengths must have shape [{batch}], got {tuple(lengths.shape)}.")
        if torch.any(lengths < 0) or torch.any(lengths > time_steps):
            raise ValueError(f"input_lengths must be in [0, {time_steps}], got {lengths.tolist()}.")

    best_paths = logits_or_posterior.argmax(dim=-1).detach().cpu()
    lengths_cpu = lengths.detach().cpu().tolist()
    decoded: list[str] = []
    for path, length in zip(best_paths, lengths_cpu):
        previous = BLANK_INDEX
        chars: list[str] = []
        for index in path[:length].tolist():
            if index != BLANK_INDEX and index != previous:
                chars.append(INDEX_TO_CHAR[int(index)])
            previous = int(index)
        decoded.append("".join(chars))
    return decoded
