# VeRD: Visible-Evidence Routing Diffusion for Occluded Text Restoration

**AAAI 2027**

PyTorch implementation of VeRD, a one-stage restoration model that injects multi-scale visible image features into a conditional diffusion U-Net through 17 independent static gates. It restores occluded RGB text crops without an explicit structure prior or OCR input.

## Installation

Python 3.10 is recommended. Install PyTorch and torchvision for your platform, then:

```bash
python -m pip install -r requirements.txt
```

## Pretrained checkpoints

| Model | Checkpoint | Download |
|---|---|---|
| VeRD (500K, paper model) | `verd_main_500k.pth` | [Google Drive](https://drive.google.com/file/d/1pZ4fKFfoIoBIEcDu249gUBx371Xy_vPn/view?usp=drive_link) |
| VeRD (300K, intermediate) | `verd_300k.pth` | [Google Drive](https://drive.google.com/file/d/14uHPskQeF7mUGoUtr-xRwNStWTdAJeT1/view?usp=drive_link) |
| VeRD (200K, intermediate) | `verd_200k.pth` | [Google Drive](https://drive.google.com/file/d/14BBTBZWtABxwiHF4aryCEFGJ6-UoAykR/view?usp=drive_link) |

Download a checkpoint into `weights/`. The 500K checkpoint is the paper model; intermediate checkpoints are provided for convenience. To use either intermediate checkpoint, change the `--checkpoint` path below. Keep the model configuration unchanged.

## Inference

Restore an image directory using one-step DDIM:

```bash
python scripts/infer.py --input-dir /path/to/occluded_images \
  --checkpoint weights/verd_main_500k.pth \
  --output-dir runs/demo --device cuda:0
```

Use `--device cpu` for CPU inference. The input is resized to 256×64 RGB.

## Dataset

OTR-Bench: [ModelScope](https://modelscope.cn/datasets/xuancx/OTR-Bench-L) (public) · [Hugging Face](https://huggingface.co/datasets/xuancx/OTR-Bench) (mirror pending public release). The dataset is intended for non-commercial academic research; see the dataset card for source-specific terms and attribution.

| Split | OTR-Bench-L | OTR-Bench-S |
|---|---:|---:|
| Train | 222,260 | 9,000 |
| Validation | 11,112 | 1,200 |
| Test | 4,630 | 2,000 |

Use L for the paper results; L and S share reference crops and should not be pooled.

The model code uses a legacy manifest layout (not the mirrors' embedded-image Parquet directly). Prepare the local paired PNG files and manifests separately:

```text
data/benchmark/full_dataset_v1/
├── train_manifest.parquet
├── test_manifest.csv
└── images/
    ├── train/
    ├── train_clean/
    ├── test/
    └── test_clean/
```

Required manifest fields: `image_path` (occluded RGB), `clean_path` (reference RGB), `transcript` (reference word; preserve literal strings). Retain the original `occluder_type`, `target_ratio`, `clean_id` and row order for paper-compatible evaluation. Paths may be absolute or repository-root-relative, and input filename stems must be unique. For the main VeRD training recipe, no mask assets or transcript supervision are used. The bundled loader does not directly consume the mirror's image-byte fields.

## Training

```bash
python scripts/train.py --config configs/verd_main.yaml --gpu-ids 0 \
  --seed 1234 --dataset-root data/benchmark/full_dataset_v1 \
  --output-root runs/train
```

The paper recipe uses one CUDA GPU, batch size 8, Adam (1e-4), 500K updates, 2,000 training diffusion steps, L1 image loss, RGB 64×256, and no flips. Use the default training phase; the CLI's short debugging options are not full training runs.

## Evaluation

For the prepared L test manifest:

```bash
python scripts/infer.py --manifest data/benchmark/full_dataset_v1/test_manifest.csv \
  --checkpoint weights/verd_main_500k.pth --expected-count 4630 \
  --output-dir runs/test --device cuda:0

python scripts/evaluate.py --manifest data/benchmark/full_dataset_v1/test_manifest.csv \
  --dataset-root . --expected-count 4630 --output VeRD runs/test \
  --out-dir runs/scores --ocr-backend easyocr --ocr-backend paddleocrv6
```

Install scoring dependencies with `python -m pip install -r requirements-ocr.txt` and follow the [OCR evaluation instructions](docs/EVALUATION.md) for the required reader weights.

Historical VeRD results on OTR-Bench-L:

| PSNR (dB) | SSIM | EasyOCR Acc (%) | EasyOCR CER (%) | PP-OCRv6 Acc (%) | PP-OCRv6 CER (%) |
|---:|---:|---:|---:|---:|---:|
| 36.96 | 0.9659 | 65.79 | 14.33 | 90.95 | 2.79 |

## Code

- `external/GSDM/model/sr3_modules/unet_true_controlnet.py`: VeRD network and gated feature routing.
- `external/GSDM/model/sr3_modules/diffusion.py`: diffusion objective and sampler.
- `configs/verd_main.yaml`: paper configuration.
- `scripts/train.py`, `scripts/infer.py`, `scripts/evaluate.py`: training, inference and evaluation.

## Citation and acknowledgement

Please cite *VeRD: Visible-Evidence Routing Diffusion for Occluded Text Restoration* (AAAI 2027). The publisher's finalized citation and DOI will be added when confirmed.

VeRD code is released under the [MIT License](LICENSE). The restoration code builds on [GSDM](https://github.com/blackprotoss/GSDM); its original upstream [MIT license](external/GSDM/LICENSE) is retained. Model weights and datasets are distributed separately; see [third-party notices](THIRD_PARTY_NOTICES.md).
