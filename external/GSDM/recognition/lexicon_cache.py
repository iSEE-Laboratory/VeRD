"""Versioned, transcript-free-at-read-time lexicon hypothesis cache."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch


SCHEMA_VERSION = 1


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lexicon_fingerprint(log_priors: Mapping[str, float]) -> str:
    payload = "\n".join(f"{word}\t{float(prior):.12g}" for word, prior in sorted(log_priors.items()))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_cache_tensors(tensors: Mapping[str, Any], *, expected_indices: torch.Tensor | None = None) -> None:
    required = {"sample_index", "char_marginals", "char_entropy", "char_valid_mask", "lexicon_confidence", "fallback_used"}
    missing = required.difference(tensors)
    if missing: raise ValueError(f"Cache tensors missing required fields: {sorted(missing)}")
    index = tensors["sample_index"]; count = int(index.numel())
    if index.ndim != 1 or len(torch.unique(index)) != count: raise ValueError("Cache sample_index values are not one-to-one.")
    for name, value in tensors.items():
        if torch.is_tensor(value) and value.ndim and value.shape[0] != count: raise ValueError(f"Cache tensor {name} has first dim {value.shape[0]}, expected {count}.")
    q, entropy, valid = tensors["char_marginals"], tensors["char_entropy"], tensors["char_valid_mask"]
    if q.ndim != 3 or q.shape[:2] != entropy.shape or entropy.shape != valid.shape: raise ValueError("Character cache shapes are inconsistent.")
    if not torch.isfinite(q).all() or bool((q < 0).any()): raise ValueError("char_marginals must be finite and non-negative.")
    if not torch.isfinite(entropy).all(): raise ValueError("char_entropy must be finite.")
    sums = q.sum(dim=-1); valid_sums = sums[valid]
    if valid_sums.numel() and not torch.allclose(valid_sums, torch.ones_like(valid_sums), atol=1e-4, rtol=1e-4): raise ValueError("Valid char_marginals must sum to one.")
    if bool((q[~valid] != 0).any()) or bool((entropy[~valid] != 0).any()): raise ValueError("Invalid character positions must be zero-masked.")
    confidence = tensors["lexicon_confidence"]
    if not torch.isfinite(confidence).all() or bool((confidence < 0).any()) or bool((confidence > 1).any()): raise ValueError("lexicon_confidence must be in [0,1].")
    if tensors["fallback_used"].dtype != torch.bool: raise ValueError("fallback_used must be bool.")
    if expected_indices is not None and not torch.equal(torch.sort(index).values, torch.sort(expected_indices).values): raise ValueError("Cache sample_index set differs from manifest.")


def save_cache(path: str | Path, *, metadata: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    validate_cache_tensors(tensors)
    torch.save({"schema_version": SCHEMA_VERSION, "metadata": dict(metadata), "tensors": dict(tensors)}, destination)


def load_cache(path: str | Path, *, expected: Mapping[str, Any] | None = None) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported lexicon cache schema: {payload.get('schema_version')}")
    metadata = payload["metadata"]
    for key, expected_value in (expected or {}).items():
        actual = metadata.get(key)
        if actual != expected_value:
            raise ValueError(f"Lexicon cache metadata mismatch for {key}: expected {expected_value!r}, got {actual!r}")
    tensors = payload["tensors"]
    validate_cache_tensors(tensors)
    return payload

class LexiconCacheStore:
    """CPU-resident cache indexed by stable manifest sample_index."""
    def __init__(self, path: str | Path, expected: Mapping[str, Any], *, mapping_mode: str = "real", mapping_seed: int = 1234) -> None:
        payload=load_cache(path,expected=expected); self.metadata=payload["metadata"]; self.tensors=payload["tensors"]
        self.row={int(v):i for i,v in enumerate(self.tensors["sample_index"].tolist())}
        self.mapping_mode = str(mapping_mode).lower()
        self.mapping_seed = int(mapping_seed)
        if self.mapping_mode not in {"real", "shuffled"}:
            raise ValueError(f"Unknown lexicon cache mapping_mode={mapping_mode!r}")
        indices = self.tensors["sample_index"].to(torch.long).cpu()
        self.source_index = indices
        if self.mapping_mode == "shuffled":
            # One global, deterministic derangement; no sample may retain its
            # own cache row.  Unlike per-batch shuffle, this is invariant to
            # worker/batch order and is valid for an entire train trajectory.
            generator = torch.Generator(device="cpu"); generator.manual_seed(self.mapping_seed)
            for _ in range(100):
                candidate = indices[torch.randperm(len(indices), generator=generator)]
                if not torch.equal(candidate, indices) and not bool((candidate == indices).any()):
                    self.source_index = candidate
                    break
            else:
                raise RuntimeError("Failed to construct lexicon-cache derangement")
        payload_bytes = "\n".join(f"{int(a)}->{int(b)}" for a,b in zip(indices.tolist(), self.source_index.tolist())).encode("utf-8")
        self.mapping_fingerprint = hashlib.sha256(payload_bytes).hexdigest()
    def lookup(self, sample_index: torch.Tensor, device: torch.device) -> dict[str, torch.Tensor]:
        rows=[]
        for value in sample_index.detach().cpu().tolist():
            if int(value) not in self.row: raise KeyError(f"lexicon cache missing sample_index={value}")
            target_row = self.row[int(value)]
            source_id = int(self.source_index[target_row])
            rows.append(self.row[source_id])
        ids=torch.tensor(rows,dtype=torch.long)
        return {n:v.index_select(0,ids).to(device,non_blocking=True) for n,v in self.tensors.items() if torch.is_tensor(v) and v.ndim and v.shape[0]==len(self.row)}
