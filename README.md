<div align="center">

<h2>VeRD: Visible-Evidence Routing Diffusion for Occluded Text Restoration</h2>

<a href="https://github.com/wzj-xuancx">Zi-Jun Wang</a> &nbsp;·&nbsp;
<a href="https://github.com/Yu-Lin1">Yu Lin</a> &nbsp;·&nbsp;
Zhilin Zhao

iSEE Laboratory · Sun Yat-sen University

<h3>AAAI 2027</h3>

[![Paper](https://img.shields.io/badge/Paper-Coming%20soon-lightgrey)](#-citation)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-OTR--Bench-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/xuancx/OTR-Bench)
[![ModelScope](https://img.shields.io/badge/ModelScope-OTR--Bench-6745E5)](https://modelscope.cn/datasets/xuancx/OTR-Bench-L)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-Google%20Drive-4285F4?logo=googledrive&logoColor=white)](#-pretrained-checkpoints)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

</div>

PyTorch implementation of VeRD, a one-stage restoration model that injects multi-scale visible image features into a conditional diffusion U-Net through 17 independent static gates. It restores occluded RGB text crops without an explicit structure prior or OCR input.

## 🚀 Environment Setup

Clone the official repository and install dependencies. Python 3.10 is recommended.

```bash
git clone https://github.com/iSEE-Laboratory/VeRD.git
cd VeRD

# Optional: create a clean environment
conda create -n verd python=3.10 -y
conda activate verd
```

Install PyTorch and torchvision for your CUDA or CPU platform using the [official installation guide](https://pytorch.org/get-started/locally/), then:

```bash
python -m pip install -r requirements.txt
```

## 📥 Pretrained Checkpoints

| Model | Checkpoint | Download |
|---|---|---|
| VeRD (500K, paper model) | `verd_main_500k.pth` | [Google Drive](https://drive.google.com/file/d/1pZ4fKFfoIoBIEcDu249gUBx371Xy_vPn/view?usp=drive_link) |
| VeRD (300K, intermediate) | `verd_300k.pth` | [Google Drive](https://drive.google.com/file/d/14uHPskQeF7mUGoUtr-xRwNStWTdAJeT1/view?usp=drive_link) |
| VeRD (200K, intermediate) | `verd_200k.pth` | [Google Drive](https://drive.google.com/file/d/14BBTBZWtABxwiHF4aryCEFGJ6-UoAykR/view?usp=drive_link) |

Download a checkpoint into `weights/`. The 500K checkpoint is the paper model; intermediate checkpoints are provided for convenience. To use either intermediate checkpoint, change the `--checkpoint` path below. Keep the model configuration unchanged.

## 📦 Dataset

OTR-Bench: [ModelScope](https://modelscope.cn/datasets/xuancx/OTR-Bench-L) · [Hugging Face](https://huggingface.co/datasets/xuancx/OTR-Bench). The dataset is intended for non-commercial academic research; see the dataset card for source-specific terms and attribution.

| Split | OTR-Bench-L | OTR-Bench-S |
|---|---:|---:|
| Train | 222,260 | 9,000 |
| Validation | 11,112 | 1,200 |
| Test | 4,630 | 2,000 |

Use L for the paper results; L and S share reference crops and should not be pooled.

The model code uses a legacy manifest layout (not the mirrors' embedded-image Parquet directly). Extract the paired RGB images and prepare the manifests in the following layout:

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

## 🏋️ Training

```bash
python scripts/train.py --config configs/verd_main.yaml --gpu-ids 0 \
  --seed 1234 --dataset-root data/benchmark/full_dataset_v1 \
  --output-root runs/train
```

The paper recipe uses one CUDA GPU, batch size 8, Adam (1e-4), 500K updates, 2,000 training diffusion steps, L1 image loss, RGB 64×256, and no flips. Use the default training phase; the CLI's short debugging options are not full training runs.

## ⚡ Inference

Restore an image directory using one-step DDIM:

```bash
python scripts/infer.py --input-dir /path/to/occluded_images \
  --checkpoint weights/verd_main_500k.pth \
  --output-dir runs/demo --device cuda:0
```

Use `--device cpu` for CPU inference. The input is resized to 256×64 RGB.

## 🌟 Evaluation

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

## 🗂️ Code Structure

- `external/GSDM/model/sr3_modules/unet_true_controlnet.py`: VeRD network and gated feature routing.
- `external/GSDM/model/sr3_modules/diffusion.py`: diffusion objective and sampler.
- `configs/verd_main.yaml`: paper configuration.
- `scripts/train.py`, `scripts/infer.py`, `scripts/evaluate.py`: training, inference and evaluation.

## 🙏 Acknowledgements

VeRD builds on [GSDM](https://github.com/blackprotoss/GSDM). We thank its authors for making their implementation publicly available.

Our code is released under the [MIT License](LICENSE); the upstream [MIT license](external/GSDM/LICENSE) is retained. Model weights and datasets are distributed separately; see [third-party notices](THIRD_PARTY_NOTICES.md).

## 📝 Citation

If VeRD or OTR-Bench is useful for your research, please cite:

```bibtex
@inproceedings{wang2027verd,
  title     = {VeRD: Visible-Evidence Routing Diffusion for Occluded Text Restoration},
  author    = {Wang, Zi-Jun and Lin, Yu and Zhao, Zhilin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

The paper link and final bibliography details will be added when the proceedings are available.
