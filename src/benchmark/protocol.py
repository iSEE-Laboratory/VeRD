"""Frozen benchmark protocol: normalization and task definitions."""

import re
from pathlib import Path
from typing import Dict, Any
import yaml


def normalize_text(text: str) -> str:
    """Normalize text using the original AAAI evaluation protocol.

    Remove all non-alphanumeric characters from the full string and uppercase
    the result. This intentionally does not truncate to the first token.
    """
    if text is None:
        return ""
    text = str(text).strip()
    if not text:
        return ""
    return re.sub(r"[^0-9A-Za-z]", "", text).upper()


def load_protocol(config_path: Path) -> Dict[str, Any]:
    """Load benchmark protocol from exp04.yaml config."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    return {
        "prompt": cfg["task"]["prompt"],
        "max_new_tokens": cfg["task"]["max_new_tokens"],
        "lowercase": cfg["normalization"]["lowercase"],
        "alphanumeric_only": cfg["normalization"]["alphanumeric_only"],
        "first_token": cfg["normalization"]["first_token"],
        "bootstrap_iters": cfg["reporting"]["bootstrap_iters"],
        "confidence": cfg["reporting"]["confidence"],
    }
