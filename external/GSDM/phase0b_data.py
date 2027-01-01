from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from PIL import Image, PngImagePlugin
from torch.utils.data import Dataset

# Full-dataset PNGs can carry large iCCP/text chunks. The pixels are trusted
# local benchmark data, so allow PIL to read those metadata chunks consistently.
PngImagePlugin.MAX_TEXT_CHUNK = max(PngImagePlugin.MAX_TEXT_CHUNK, 64 * 1024 * 1024)
PngImagePlugin.MAX_TEXT_MEMORY = max(PngImagePlugin.MAX_TEXT_MEMORY, 256 * 1024 * 1024)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path, base: Path | None = None) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    if base is not None and (base / p).exists():
        return base / p
    root = repo_root()
    if (root / p).exists():
        return root / p
    return p


def load_manifest(root: str | Path, split: str, keep_clean: bool = False) -> pd.DataFrame:
    root = resolve_path(root)
    df = pd.read_parquet(root / f"{split}_manifest.parquet")
    if "occluder_type" in df.columns:
        if not keep_clean:
            df = df[df["occluder_type"].astype(str).str.lower() != "none"].copy()
        df = df[df["occluder_type"].astype(str).str.lower() != "clean"].copy()
    return df.reset_index(drop=True)


def _replace_dir(path: Path, old: str, new: str) -> Path:
    parts = list(path.parts)
    for i, part in enumerate(parts):
        if part == old:
            parts[i] = new
            return Path(*parts)
    return path


def head_path(row, head: str) -> Path:
    head = head.lower()
    if head == "text":
        return Path(row["mtext_path"])
    if head == "mask":
        return Path(row["mask_path"])
    if head == "miss":
        return Path(row["mmiss_path"])

    mask_path = Path(row["mask_path"])
    if head == "support":
        return _replace_dir(mask_path, "masks", "masks_support").with_name(
            mask_path.name.replace("_mask.png", "_support.png")
        )
    if head == "soft":
        return _replace_dir(mask_path, "masks", "masks_soft").with_name(
            mask_path.name.replace("_mask.png", "_soft.png")
        )
    if head in ("edge", "skeleton"):
        clean_id = str(row["clean_id"])
        return _replace_dir(mask_path, "masks", f"masks_{head}").with_name(f"{clean_id}.png")
    raise ValueError(f"Unknown Phase0b head: {head}")


def _resize(img: Image.Image, resolution: Iterable[int]) -> Image.Image:
    h, w = [int(x) for x in resolution]
    return img.resize((w, h), Image.BILINEAR)


def _open_image_with_retry(
    path: Path, mode: str, retries: int = 5, delay_s: float = 0.25
) -> Image.Image:
    last_error: OSError | None = None
    for attempt in range(retries):
        try:
            with Image.open(path) as img:
                return img.convert(mode)
        except OSError as exc:
            last_error = exc
            if attempt + 1 >= retries:
                break
            time.sleep(delay_s * (2**attempt))
    raise OSError(f"Failed to read image after {retries} attempts: {path}") from last_error


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[:, :, None]
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_rgb(path: Path, resolution: Iterable[int], scale_minus_one: bool) -> torch.Tensor:
    img = _resize(_open_image_with_retry(path, "RGB"), resolution)
    tensor = _pil_to_tensor(img)
    if scale_minus_one:
        tensor = tensor * 2 - 1
    return tensor


def load_gray(path: Path, resolution: Iterable[int]) -> torch.Tensor:
    img = _resize(_open_image_with_retry(path, "L"), resolution)
    return _pil_to_tensor(img)


def load_aux_soft(row, root: Path, resolution: Iterable[int]) -> torch.Tensor:
    """Load soft map with fallback: try masks_soft first, fall back to hard mask."""
    soft_path = resolve_path(head_path(row, "soft"), root)
    if soft_path.exists():
        return load_gray(soft_path, resolution)
    # Fallback: load hard mask as soft proxy
    mask_path = resolve_path(Path(row["mask_path"]), root)
    return load_gray(mask_path, resolution)


def load_aux_text(row, root: Path, resolution: Iterable[int]) -> torch.Tensor:
    """Load GT text map from mtext_path."""
    text_path = resolve_path(head_path(row, "text"), root)
    return load_gray(text_path, resolution)


def load_aux_head(row, root: Path, resolution: Iterable[int], head: str) -> torch.Tensor:
    """Load one grayscale structure target for training supervision."""
    head = head.lower()
    if head == "soft":
        return load_aux_soft(row, root, resolution)
    if head == "text":
        return load_aux_text(row, root, resolution)
    p = resolve_path(head_path(row, head), repo_root())
    return load_gray(p, resolution)


class Phase0BSPMDataset(Dataset):
    """Train SPM from corrupted RGB to one or more supervision heads.

    Heads are loaded from our restoration-v2 style dataset. They are training
    supervision only; test-time GSDM still receives just corrupted RGB and uses
    SPM-predicted heads.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        resolution: Iterable[int],
        heads: list[str],
        limit: int | None = None,
    ):
        self.root = resolve_path(root)
        self.split = split
        self.resolution = list(resolution)
        self.heads = [h.lower() for h in heads]
        # SPM should also see clean images to learn zero-structure prediction
        self.df = load_manifest(self.root, split, keep_clean=True)
        if limit:
            self.df = self.df.iloc[:limit].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image_path = resolve_path(row["image_path"], repo_root())
        x = load_rgb(image_path, self.resolution, scale_minus_one=False)

        # Clean images have no occlusion → all masks are zero
        occluder = str(row["occluder_type"]).strip().lower()
        if occluder in ("none", "clean"):
            n_heads = len(self.heads)
            targets = torch.zeros(n_heads, *self.resolution)
            return x, targets

        targets = []
        for head in self.heads:
            p = resolve_path(head_path(row, head), repo_root())
            targets.append(load_gray(p, self.resolution))
        return x, torch.cat(targets, dim=0)


class Phase0BRMDataset(Dataset):
    """Official GSDM RM dataset backed by our parquet manifest."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        resolution: Iterable[int],
        train: bool = True,
        limit: int | None = None,
        keep_clean: bool = True,
        return_aux_maps: bool = False,
        aux_heads: list[str] | None = None,
        augment_flip: bool = False,
    ):
        self.root = resolve_path(root)
        self.split = split
        self.resolution = list(resolution)
        self.train = train
        self.keep_clean = bool(keep_clean)
        self.return_aux_maps = bool(return_aux_maps)
        self.augment_flip = bool(augment_flip)
        self.aux_heads = [h.lower() for h in (aux_heads or [])]
        self.df = load_manifest(self.root, split, keep_clean=self.keep_clean)
        if self.return_aux_maps and not {"mask_path", "mtext_path", "mmiss_path"}.issubset(self.df.columns):
            raise ValueError("Auxiliary maps require original mask assets; the image-only adapter is for VeRD.")
        if limit:
            self.df = self.df.iloc[:limit].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        corrupted = load_rgb(resolve_path(row["image_path"], repo_root()), self.resolution, True)
        gt = load_rgb(resolve_path(row["clean_path"], repo_root()), self.resolution, True)
        flip_w = False
        flip_h = False

        # Load aux maps before flips so we can apply consistent augmentation.
        aux_maps: dict[str, torch.Tensor] = {}
        if self.return_aux_maps:
            occluder = str(row["occluder_type"]).strip().lower()
            if occluder in ("none", "clean"):
                # Clean / no-occlusion: return zero maps.
                for head in self.aux_heads:
                    aux_maps[head] = torch.zeros(1, *self.resolution)
            else:
                for head in self.aux_heads:
                    aux_maps[head] = load_aux_head(row, self.root, self.resolution, head)

        # Apply same random flips to corrupted, gt, and aux maps
        if self.train and self.augment_flip:
            if torch.rand(1) < 0.5:
                flip_w = True
                corrupted = torch.flip(corrupted, dims=[2])
                gt = torch.flip(gt, dims=[2])
                aux_maps = {k: torch.flip(v, dims=[2]) for k, v in aux_maps.items()}
            if torch.rand(1) < 0.5:
                flip_h = True
                corrupted = torch.flip(corrupted, dims=[1])
                gt = torch.flip(gt, dims=[1])
                aux_maps = {k: torch.flip(v, dims=[1]) for k, v in aux_maps.items()}

        text = str(row.get("transcript", "")).strip().lower()

        result = {
            "sample_index": torch.tensor(idx, dtype=torch.long),
            "corrupted": corrupted,
            "gt": gt,
            "text": text,
            "flip_w": torch.tensor(flip_w, dtype=torch.bool),
            "flip_h": torch.tensor(flip_h, dtype=torch.bool),
        }
        if self.return_aux_maps:
            for head, tensor in aux_maps.items():
                result[f"aux_{head}"] = tensor
        return result


def expand_structure_for_rm(sp: torch.Tensor, repeat: int = 1) -> torch.Tensor:
    if repeat <= 1:
        return sp
    return sp.repeat_interleave(repeat, dim=1)
