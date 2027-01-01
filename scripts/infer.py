"""Restore RGB images with the paper VeRD checkpoint and one-step DDIM."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'external/GSDM'), str(ROOT)]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(config, checkpoint, device):
    import torch
    import yaml
    from model.networks import define_G

    options = yaml.safe_load(Path(config).read_text())
    diffusion = options['model']['diffusion']
    if (list(diffusion['image_size']) != [64, 256] or diffusion['channels'] != 3
            or diffusion['sampling_timesteps'] != 1 or not diffusion['conditional']):
        raise ValueError('This entry requires conditional RGB, 64x256, one-step DDIM.')
    if options['model']['which_model_G'] != 'sr3_true_controlnet':
        raise ValueError('This entry is for the RGB-only paper VeRD model.')
    if options.get('SPM', {}).get('heads'):
        raise ValueError('VeRD inference must not use an SPM or GT structure.')
    control = options['model']['unet']['true_controlnet']
    if (control.get('gate_mode') != 'per_scale'
            or control.get('condition_channels') != 3):
        raise ValueError('Choose the paper configuration with independent static RGB gates.')
    if control['control_source'] != 'corrupted':
        raise ValueError('The control input must be the occluded RGB image.')
    options.update(phase='val', gpu_ids=[], distributed=False)
    network = define_G(options)
    # Register the saved TRAIN schedule buffers before strict tensor loading.
    network.set_new_noise_schedule(options['model']['beta_schedule']['train'], device='cpu')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    network.load_state_dict(state, strict=True)
    network.set_new_noise_schedule(options['model']['beta_schedule']['val'], device='cpu')
    return network.to(device).eval()


def restore_tensor(network, corrupted, seed):
    """Accept only normalized occluded RGB; no clean image or text is used."""
    import torch

    if corrupted.ndim != 4 or tuple(corrupted.shape[1:]) != (3, 64, 256):
        raise ValueError('Expected BCHW RGB input with spatial shape 64x256.')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    latent = torch.randn(tuple(corrupted.shape), generator=generator, dtype=torch.float32)
    level = float(network.sqrt_alphas_cumprod_prev[network.num_timesteps])
    noise_level = torch.full((corrupted.shape[0], 1), level,
                             dtype=torch.float32, device=corrupted.device)
    with torch.no_grad():
        return network._denoise(
            torch.cat([corrupted, latent.to(corrupted.device)], dim=1),
            noise_level, control_condition=corrupted,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--input-dir', type=Path)
    inputs.add_argument('--manifest', type=Path)
    parser.add_argument('--dataset-root', type=Path, default=ROOT)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/verd_main.yaml')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--checkpoint-sha256', help='Optional expected SHA256; mismatches fail before weight loading.')
    parser.add_argument('--expected-count', type=int, help='Require this many inputs before applying --limit.')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive.')
    if args.expected_count is not None and args.expected_count <= 0:
        parser.error('--expected-count must be positive.')
    if args.input_dir:
        paths = sorted(p for p in args.input_dir.iterdir()
                       if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.webp', '.bmp'})
    else:
        if args.manifest.suffix.lower() == '.parquet':
            import pandas as pd
            rows = pd.read_parquet(args.manifest).to_dict('records')
        else:
            with args.manifest.open(newline='') as source:
                rows = list(csv.DictReader(source))
        paths = [Path(str(row['image_path'])) for row in rows]
        paths = [p if p.is_absolute() else args.dataset_root / p for p in paths]
    if not paths:
        parser.error('No input images found.')
    if len({p.stem.casefold() for p in paths}) != len(paths):
        parser.error('Input image stems must be unique to prevent output overwrites.')
    requested = len(paths)
    if args.expected_count is not None and requested != args.expected_count:
        parser.error(f'Expected {args.expected_count} inputs, found {requested}.')
    paths = paths[:args.limit] if args.limit is not None else paths
    absent = [str(p) for p in paths if not p.is_file()]
    if absent:
        raise FileNotFoundError(f'{len(absent)} missing input files, e.g. {absent[:3]}')
    checkpoint_hash = sha256(args.checkpoint)
    if args.checkpoint_sha256 is not None and checkpoint_hash.lower() != args.checkpoint_sha256.lower():
        raise ValueError('Checkpoint SHA256 mismatch.')
    import numpy as np
    import torch
    from PIL import Image
    from tqdm import tqdm

    torch.set_num_threads(4)
    device = torch.device(args.device)
    model = load_model(args.config, args.checkpoint, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    collisions = [p.stem + '.png' for p in paths if (args.output_dir / (p.stem + '.png')).exists()]
    if collisions or (args.output_dir / 'inference_record.json').exists():
        raise FileExistsError('Use a new output directory; refusing to overwrite predictions or run metadata.')
    output_records = []
    for position, path in enumerate(tqdm(paths, desc='VeRD')):
        with Image.open(path) as image:
            rgb = image.convert('RGB').resize((256, 64), Image.Resampling.BILINEAR)
            array = np.asarray(rgb, dtype=np.float32).copy() / 255.0
        corrupted = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1
        output = restore_tensor(model, corrupted, args.seed + position * 1009)
        rgb = ((output[0].detach().cpu().clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).numpy()
        target = args.output_dir / (path.stem + '.png')
        Image.fromarray(np.rint(rgb).astype(np.uint8)).save(target)
        output_records.append({'filename': target.name, 'sha256': sha256(target),
                               'sample_seed': args.seed + position * 1009})
    report = {'checkpoint_sha256': checkpoint_hash,
              'config_sha256': sha256(args.config), 'requested': requested,
              'written': len(output_records), 'smoke': args.limit is not None,
              'sampling': 'one-step DDIM; CPU float32 latent seed + 1009*manifest_position',
              'historical_export_rng_replay': False, 'outputs': output_records}
    (args.output_dir / 'inference_record.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
