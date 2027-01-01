#!/usr/bin/env python3
"""Unified text-image inpainting evaluation for baseline outputs.

The OCR protocol follows the original GSDM recognition evaluation:
- EasyOCR is run per image with detail boxes.
- Text boxes are sorted left-to-right and concatenated without spaces.
- Text is normalized by removing non-alphanumeric characters and uppercasing.

OCR backends can be enabled with --ocr-backend:
- easyocr: original protocol.
- paddleocrv6: PaddleOCR PP-OCRv6 detection + recognition, with whole-image
  recognition fallback when detection returns no text.
"""

import argparse
import csv
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_ROOT = PROJECT_ROOT / ".cache"
DEFAULT_PPOCRV6_DET_DIR = (
    PROJECT_ROOT / "models" / "PaddlePaddle" / "PP-OCRv6_medium_det_safetensors"
)
DEFAULT_PPOCRV6_REC_DIR = (
    PROJECT_ROOT / "models" / "PaddlePaddle" / "PP-OCRv6_medium_rec_safetensors"
)
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(DEFAULT_CACHE_ROOT / "paddlex"))
os.environ.setdefault("HF_HOME", str(DEFAULT_CACHE_ROOT / "huggingface"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(DEFAULT_CACHE_ROOT / "huggingface" / "transformers"))
os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "huggingface")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_CACHE_ROOT / "matplotlib"))

import pandas as pd


IMG_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".webp"]


def norm_text(text):
    text = str(text).strip()
    text = re.sub(r"[^0-9A-Za-z]", "", text)
    return text.upper()


def edit_distance(a, b):
    a = list(a)
    b = list(b)
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))
            prev = cur
    return dp[-1]


def wer(pred, target):
    pred_words = str(pred).strip().split()
    target_words = str(target).strip().split()
    return edit_distance(pred_words, target_words) / max(len(target_words), 1)


class EasyOCRBackend:
    name = "easyocr"
    pred_column = "easyocr_pred"
    conf_column = "easyocr_conf"

    def __init__(self, gpu=False):
        import easyocr

        self.reader = easyocr.Reader(["en"], gpu=gpu)
        self.last_mode = "det_rec"

    def read(self, img_path):
        self.last_mode = "det_rec"
        try:
            results = self.reader.readtext(str(img_path), detail=1, paragraph=False)
        except Exception as exc:
            raise RuntimeError(f"EasyOCR failed for {img_path}") from exc

        if not results:
            return "", 0.0

        results = sorted(results, key=lambda item: item[0][0][0])
        texts = []
        confs = []
        for _box, text, conf in results:
            texts.append(str(text))
            confs.append(float(conf))
        return "".join(texts), sum(confs) / max(len(confs), 1)


def _mean_numeric(values):
    nums = []
    for value in values:
        try:
            nums.append(float(value))
        except Exception:
            continue
    return sum(nums) / max(len(nums), 1) if nums else 0.0


def _recursive_collect(obj, text_keys, score_keys):
    texts = []
    scores = []

    if isinstance(obj, dict):
        for key, value in obj.items():
            key_l = str(key).lower()
            if key_l in text_keys:
                if isinstance(value, (list, tuple)):
                    texts.extend(str(item) for item in value if str(item).strip())
                elif str(value).strip():
                    texts.append(str(value))
            elif key_l in score_keys:
                if isinstance(value, (list, tuple)):
                    scores.extend(value)
                else:
                    scores.append(value)
            else:
                child_texts, child_scores = _recursive_collect(value, text_keys, score_keys)
                texts.extend(child_texts)
                scores.extend(child_scores)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            child_texts, child_scores = _recursive_collect(item, text_keys, score_keys)
            texts.extend(child_texts)
            scores.extend(child_scores)
    elif hasattr(obj, "json"):
        try:
            child_texts, child_scores = _recursive_collect(obj.json, text_keys, score_keys)
            texts.extend(child_texts)
            scores.extend(child_scores)
        except Exception:
            pass
    elif hasattr(obj, "__dict__"):
        child_texts, child_scores = _recursive_collect(vars(obj), text_keys, score_keys)
        texts.extend(child_texts)
        scores.extend(child_scores)

    return texts, scores


class PaddleOCRV6Backend:
    name = "paddleocrv6"
    pred_column = "paddleocrv6_pred"
    conf_column = "paddleocrv6_conf"

    def __init__(self, gpu=False):
        from paddleocr import PaddleOCR
        from paddlex import create_model

        if not DEFAULT_PPOCRV6_DET_DIR.is_dir() or not DEFAULT_PPOCRV6_REC_DIR.is_dir():
            raise FileNotFoundError("Place both PP-OCRv6 model directories under models/PaddlePaddle/; see docs/EVALUATION.md.")
        kwargs = {
            "text_detection_model_name": "PP-OCRv6_medium_det",
            "text_recognition_model_name": "PP-OCRv6_medium_rec",
            "engine": "transformers",
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
        }
        if gpu:
            kwargs["device"] = "gpu:0"
        else:
            kwargs["device"] = "cpu"
        if DEFAULT_PPOCRV6_DET_DIR.exists():
            kwargs["text_detection_model_dir"] = str(DEFAULT_PPOCRV6_DET_DIR)
        if DEFAULT_PPOCRV6_REC_DIR.exists():
            kwargs["text_recognition_model_dir"] = str(DEFAULT_PPOCRV6_REC_DIR)

        try:
            self.ocr = PaddleOCR(**kwargs)
        except TypeError:
            kwargs.pop("device", None)
            self.ocr = PaddleOCR(**kwargs)

        self.recognizer = create_model(
            model_name="PP-OCRv6_medium_rec",
            model_dir=str(DEFAULT_PPOCRV6_REC_DIR),
            engine="transformers",
            device="gpu:0" if gpu else "cpu",
        )
        self.last_mode = "det_rec"

    def _recognize_full_image(self, img_path):
        outputs = list(self.recognizer.predict(str(img_path), batch_size=1))
        if not outputs:
            return "", 0.0
        payload = getattr(outputs[0], "json", outputs[0])
        if isinstance(payload, dict) and isinstance(payload.get("res"), dict):
            payload = payload["res"]
        if not isinstance(payload, dict):
            return "", 0.0
        return str(payload.get("rec_text", "")), float(payload.get("rec_score", 0.0) or 0.0)

    def read(self, img_path):
        self.last_mode = "det_rec"
        try:
            results = self.ocr.predict(str(img_path))
        except Exception as exc:
            raise RuntimeError(f"PP-OCRv6 detection/recognition failed for {img_path}") from exc

        texts, scores = _recursive_collect(
            results,
            text_keys={"rec_text", "rec_texts", "text", "texts"},
            score_keys={"rec_score", "rec_scores", "score", "scores", "confidence", "conf"},
        )
        text = "".join(texts)
        if text.strip():
            return text, _mean_numeric(scores)

        self.last_mode = "full_image_rec_fallback"
        try:
            return self._recognize_full_image(img_path)
        except Exception as exc:
            raise RuntimeError(f"PP-OCRv6 full-image fallback failed for {img_path}") from exc


def build_ocr_backends(names, gpu=False):
    backends = []
    for name in names:
        key = name.strip().lower()
        if key == "easyocr":
            print("[ocr] EasyOCR official-style", flush=True)
            backends.append(EasyOCRBackend(gpu=gpu))
        elif key in {"paddleocrv6", "paddle", "ppocrv6"}:
            print("[ocr] PaddleOCR PP-OCRv6 medium det+rec", flush=True)
            backends.append(PaddleOCRV6Backend(gpu=gpu))
        else:
            raise ValueError(f"Unknown OCR backend: {name}")
    return backends


def read_rgb(path):
    import cv2
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resolve_dataset_path(value, dataset_root):
    if value is None or pd.isna(value):
        return None

    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None

    path = Path(text)
    if path.is_absolute():
        return path

    candidates = []
    if dataset_root is not None:
        dataset_root = Path(dataset_root)
        candidates.append(dataset_root / path)

        marker = dataset_root.name + "/"
        if marker in text:
            candidates.append(dataset_root / text.split(marker, 1)[1])

    candidates.append(Path.cwd() / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0] if candidates else path


def get_filename(row):
    for key in ["filename", "occluded_path", "image_path", "corrupted_path", "name", "image"]:
        if key in row and pd.notna(row[key]) and str(row[key]).strip():
            return Path(str(row[key])).name
    return None


def get_transcript(row):
    for key in ["transcript", "text", "label", "word", "gt_text", "truth", "target_text"]:
        if key in row and pd.notna(row[key]) and str(row[key]).strip():
            return str(row[key])
    return ""


def resolve_gt(row, filename, gt_dir, dataset_root):
    if gt_dir is not None:
        paired = Path(gt_dir) / filename
        if paired.exists():
            return paired

    for key in ["clean_path", "gt_path", "target_path", "label_path", "original_path"]:
        if key in row:
            path = resolve_dataset_path(row[key], dataset_root)
            if path is not None and path.exists():
                return path

    if gt_dir is not None:
        stem = Path(filename).stem
        gt_dir = Path(gt_dir)
        for ext in IMG_EXTS:
            candidate = gt_dir / (stem + ext)
            if candidate.exists():
                return candidate
    return None


def image_metrics(pred_path, gt_path):
    import cv2
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    pred = read_rgb(pred_path)
    gt = read_rgb(gt_path)
    if pred.shape != gt.shape:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
    psnr = peak_signal_noise_ratio(gt, pred, data_range=255)
    ssim = structural_similarity(gt, pred, channel_axis=2, data_range=255)
    return float(psnr), float(ssim)


def read_manifest(path):
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    label_columns = ("sample_id", "filename", "transcript", "text", "label",
                     "word", "gt_text", "truth", "target_text")
    return pd.read_csv(path, keep_default_na=False,
                       dtype={key: str for key in label_columns})


def resolve_evaluation_pairs(output_dir, manifest, gt_dir=None, dataset_root=None):
    """Reject duplicate, incomplete, or ambiguous evaluation enrollment before OCR."""
    output_dir = Path(output_dir)
    pairs = []
    seen = set()
    missing_pred, missing_gt = [], []
    for _, record in manifest.iterrows():
        row = record.to_dict()
        filename = get_filename(row)
        if not filename:
            raise ValueError("Manifest row has no valid input filename.")
        stem = Path(filename).stem
        if stem.casefold() in seen:
            raise ValueError(f"Duplicate filename stem in manifest: {stem}")
        seen.add(stem.casefold())
        transcript = get_transcript(row)
        gt_norm = norm_text(transcript)
        if not gt_norm:
            raise ValueError(f"Empty normalized reference for {filename}.")
        # Inference always writes PNG. Other evaluated outputs may use the input suffix.
        candidates = list(dict.fromkeys((output_dir / filename, output_dir / f"{stem}.png")))
        present = [p for p in candidates if p.is_file()]
        if len(present) > 1:
            raise ValueError(f"Ambiguous prediction files for {filename}: {present}")
        if not present:
            missing_pred.append(filename)
        gt_path = resolve_gt(row, filename, gt_dir, dataset_root)
        if gt_path is None or not Path(gt_path).is_file():
            missing_gt.append(filename)
        if present and gt_path is not None and Path(gt_path).is_file():
            pairs.append((row, filename, present[0], gt_path, transcript, gt_norm))
    if missing_pred or missing_gt:
        raise FileNotFoundError(
            f"Incomplete evaluation: {len(missing_pred)} missing predictions "
            f"(e.g. {missing_pred[:3]}), {len(missing_gt)} missing references "
            f"(e.g. {missing_gt[:3]}). Scores were not computed."
        )
    if not pairs:
        raise ValueError("Evaluation manifest is empty.")
    return pairs


def evaluate_output(name, output_dir, manifest, gt_dir, dataset_root, ocr_backends):
    from tqdm import tqdm
    rows = []
    pairs = resolve_evaluation_pairs(output_dir, manifest, gt_dir, dataset_root)

    for row, filename, pred_path, gt_path, transcript, gt_norm in tqdm(pairs, desc=name):
        psnr, ssim = image_metrics(pred_path, gt_path)

        result = {
            "method": name,
            "filename": filename,
            "transcript": transcript,
            "gt_norm": gt_norm,
            "psnr": psnr,
            "ssim": ssim,
            "occluder_type": row.get("occluder_type", ""),
            "target_ratio": row.get("target_ratio", ""),
        }

        first_backend = True
        for backend in ocr_backends:
            pred_text, conf = backend.read(pred_path)
            pred_norm = norm_text(pred_text)
            dist = edit_distance(pred_norm, gt_norm)
            max_len = max(len(pred_norm), len(gt_norm), 1)

            prefix = backend.name
            result.update({
                backend.pred_column: pred_text,
                f"{prefix}_pred_norm": pred_norm,
                backend.conf_column: conf,
                f"{prefix}_correct": int(pred_norm == gt_norm),
                f"{prefix}_cer": dist / max(len(gt_norm), 1),
                f"{prefix}_ned": 1.0 - dist / max_len,
                f"{prefix}_wer": wer(pred_norm, gt_norm),
                f"{prefix}_mode": getattr(backend, "last_mode", ""),
            })

            if first_backend:
                result.update({
                    "pred": pred_text,
                    "pred_norm": pred_norm,
                    "ocr_conf": conf,
                    "correct": int(pred_norm == gt_norm),
                    "cer": dist / max(len(gt_norm), 1),
                    "ned": 1.0 - dist / max_len,
                    "wer": wer(pred_norm, gt_norm),
                })
                first_backend = False

        rows.append(result)

    return pd.DataFrame(rows), 0, 0


def summarize(df, missing_pred, missing_gt, ocr_backend_names):
    summary = {
        "method": df["method"].iloc[0] if len(df) else "",
        "n": int(len(df)),
        "missing_pred": int(missing_pred),
        "missing_gt": int(missing_gt),
        "psnr": float(df["psnr"].mean()) if len(df) else float("nan"),
        "ssim": float(df["ssim"].mean()) if len(df) else float("nan"),
    }

    for name in ocr_backend_names:
        prefix = name.lower()
        correct_col = f"{prefix}_correct"
        cer_col = f"{prefix}_cer"
        ned_col = f"{prefix}_ned"
        wer_col = f"{prefix}_wer"
        conf_col = f"{prefix}_conf"
        if correct_col in df:
            summary[f"{prefix}_word_acc"] = float(df[correct_col].mean()) if len(df) else float("nan")
            summary[f"{prefix}_cer"] = float(df[cer_col].mean()) if len(df) else float("nan")
            summary[f"{prefix}_ned"] = float(df[ned_col].mean()) if len(df) else float("nan")
            summary[f"{prefix}_wer"] = float(df[wer_col].mean()) if len(df) else float("nan")
            summary[f"{prefix}_conf"] = float(df[conf_col].mean()) if len(df) else float("nan")

    if "easyocr_word_acc" in summary:
        summary.update({
            "ocr_cer": summary["easyocr_cer"],
            "ocr_ned": summary["easyocr_ned"],
            "ocr_wer": summary["easyocr_wer"],
            "ocr_conf": summary["easyocr_conf"],
        })
    elif "correct" in df:
        summary.update({
            "ocr_word_acc": float(df["correct"].mean()) if len(df) else float("nan"),
            "ocr_cer": float(df["cer"].mean()) if len(df) else float("nan"),
            "ocr_ned": float(df["ned"].mean()) if len(df) else float("nan"),
            "ocr_wer": float(df["wer"].mean()) if len(df) else float("nan"),
            "ocr_conf": float(df["ocr_conf"].mean()) if len(df) else float("nan"),
        })
    return summary


def write_text_summary(path, summaries, details, ocr_backend_names):
    lines = ["Text Inpainting Evaluation", "=" * 70]
    for summary in summaries:
        lines.extend([
            "",
            f"[{summary['method']}]",
            f"n: {summary['n']}",
            f"missing_pred: {summary['missing_pred']}",
            f"missing_gt: {summary['missing_gt']}",
            f"PSNR: {summary['psnr']:.4f}",
            f"SSIM: {summary['ssim']:.4f}",
        ])

        for backend in ocr_backend_names:
            prefix = backend.lower()
            if f"{prefix}_word_acc" not in summary:
                continue
            lines.extend([
                f"{backend} Word Acc: {summary[f'{prefix}_word_acc']:.4f}",
                f"{backend} CER: {summary[f'{prefix}_cer']:.4f}",
                f"{backend} NED: {summary[f'{prefix}_ned']:.4f}",
                f"{backend} WER: {summary[f'{prefix}_wer']:.4f}",
                f"{backend} Conf: {summary[f'{prefix}_conf']:.4f}",
            ])

        method_df = details[details["method"] == summary["method"]]
        if "occluder_type" in method_df and len(method_df):
            lines.extend(["", "By occluder_type"])
            metric_cols = ["psnr", "ssim"]
            for backend in ocr_backend_names:
                prefix = backend.lower()
                for col in [f"{prefix}_correct", f"{prefix}_cer", f"{prefix}_ned"]:
                    if col in method_df:
                        metric_cols.append(col)
            grouped = method_df.groupby("occluder_type")[metric_cols].mean()
            lines.append(grouped.to_string(float_format=lambda x: f"{x:.4f}"))
        if "target_ratio" in method_df and len(method_df):
            lines.extend(["", "By target_ratio"])
            metric_cols = ["psnr", "ssim"]
            for backend in ocr_backend_names:
                prefix = backend.lower()
                for col in [f"{prefix}_correct", f"{prefix}_cer", f"{prefix}_ned"]:
                    if col in method_df:
                        metric_cols.append(col)
            grouped = method_df.groupby("target_ratio")[metric_cols].mean()
            lines.append(grouped.to_string(float_format=lambda x: f"{x:.4f}"))

    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--gt-dir", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--output", action="append", nargs=2, metavar=("NAME", "DIR"), required=True)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--expected-count", type=int, help="Require this many manifest rows before a smoke limit.")
    parser.add_argument(
        "--ocr-backend",
        action="append",
        default=None,
        choices=["easyocr", "paddleocrv6"],
        help="OCR backend to run. Can be passed multiple times. Default: easyocr + paddleocrv6.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest(args.manifest)
    if "split" in manifest.columns:
        manifest = manifest[manifest["split"] == "test"].copy()
    enrollment = len(manifest)
    if args.expected_count is not None and enrollment != args.expected_count:
        parser.error(f"Expected {args.expected_count} test rows, found {enrollment}.")
    if args.limit is not None:
        if args.limit <= 0:
            parser.error("--limit must be positive.")
        manifest = manifest.head(args.limit).copy()
    if not len(manifest):
        parser.error("No test rows found.")
    if len({name for name, _ in args.output}) != len(args.output):
        parser.error("Output method names must be unique.")
    for name, output_dir in args.output:
        resolve_evaluation_pairs(output_dir, manifest, args.gt_dir, args.dataset_root)
    if any((out_dir / name).exists() for name in ("details.csv", "summary.csv", "summary.txt")):
        raise FileExistsError("Use a new evaluation output directory.")

    print(f"[manifest] {args.manifest}, rows={len(manifest)}", flush=True)
    print(f"[gt_dir] {args.gt_dir}", flush=True)
    print(f"[dataset_root] {args.dataset_root}", flush=True)

    ocr_backend_names = args.ocr_backend or ["easyocr", "paddleocrv6"]
    ocr_backends = build_ocr_backends(
        ocr_backend_names,
        gpu=args.gpu,
    )
    normalized_backend_names = [backend.name for backend in ocr_backends]

    summaries = []
    detail_frames = []
    for name, output_dir in args.output:
        print(f"[output] {name}: {output_dir}", flush=True)
        df, missing_pred, missing_gt = evaluate_output(
            name, output_dir, manifest, args.gt_dir, args.dataset_root, ocr_backends
        )
        detail_frames.append(df)
        summary = summarize(df, missing_pred, missing_gt, normalized_backend_names)
        summary["manifest_rows_before_limit"] = enrollment
        summary["smoke"] = args.limit is not None
        summaries.append(summary)
        print(summary, flush=True)

    details = pd.concat(detail_frames, ignore_index=True) if detail_frames else pd.DataFrame()
    details.to_csv(out_dir / "details.csv", index=False)
    pd.DataFrame(summaries).to_csv(out_dir / "summary.csv", index=False)
    write_text_summary(out_dir / "summary.txt", summaries, details, normalized_backend_names)
    print(f"[done] {out_dir}", flush=True)


if __name__ == "__main__":
    main()
