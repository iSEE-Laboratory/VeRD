# Evaluation protocol

Report the complete 4,630 test rows of OTR-Bench-L. A manifest path identifies each original row. The deterministic published one-step path uses the occluded RGB crop alone and seeds a CPU float32 Gaussian latent with 1234 + 1009 * manifest position. Match manifest ordering; this is not a bit-for-bit replay of the unrecorded historical export RNG.

Both PSNR and SSIM use aligned RGB images (resize predictions to reference shape with cubic interpolation where needed, as the historical evaluator does). Whole-word exact match and character error rate remove non-ASCII-alphanumeric characters and uppercase both sides. CER is average per-image edit distance divided by reference length. Empty OCR output is kept and counted wrong against a nonempty reference. Missing predictions, missing reference files, duplicate stems, empty target labels and runtime OCR failures now stop scoring. A partial run cannot be reported as the full benchmark; explicit --limit is a smoke test.

EasyOCR uses English detection/recognition, sorted left-to-right by the first box x-coordinate and concatenated. The original EasyOCR model filenames and the PP-OCRv6 reader names are recorded in OCR_ASSET_IDENTITIES.json. PP-OCRv6 uses medium detection and recognition with the transformers engine and a full-image recognition fallback for empty detection output. Provide the original frozen OCR assets, not a replacement version:

```text
models/PaddlePaddle/PP-OCRv6_medium_det_safetensors/
models/PaddlePaddle/PP-OCRv6_medium_rec_safetensors/
```

These third-party OCR weights are not bundled. The available canonical OCR environment is recorded in tested_environment.json. Different package/model versions can produce different exact strings; use the recorded versions for comparison. No complete new GPU training, full inference cohort or OCR evaluation was performed for this candidate; the synthetic input checks and one real CPU restoration were verified separately.
