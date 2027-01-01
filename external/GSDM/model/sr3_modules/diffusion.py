import math
import torch
from recognition.lexicon_cache import LexiconCacheStore
from torch import nn
import torch.nn.functional as F
from inspect import isfunction
from functools import partial
import numpy as np
from tqdm import tqdm

from recognition.charset import encode_batch, greedy_decode, normalize_for_ctc
from src.benchmark.metrics import cer as benchmark_cer, exact_match


def _warmup_beta(linear_start, linear_end, n_timestep, warmup_frac):
    betas = linear_end * np.ones(n_timestep, dtype=np.float64)
    warmup_time = int(n_timestep * warmup_frac)
    betas[:warmup_time] = np.linspace(
        linear_start, linear_end, warmup_time, dtype=np.float64)
    return betas


def make_beta_schedule(schedule, n_timestep, linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3):
    if schedule == "quad":
        betas = np.linspace(linear_start ** 0.5, linear_end ** 0.5, n_timestep, dtype=np.float64) ** 2
    elif schedule == "linear":
        betas = np.linspace(linear_start, linear_end, n_timestep, dtype=np.float64)
    elif schedule == "warmup10":
        betas = _warmup_beta(linear_start, linear_end, n_timestep, 0.1)
    elif schedule == "warmup50":
        betas = _warmup_beta(linear_start, linear_end, n_timestep, 0.5)
    elif schedule == "const":
        betas = linear_end * np.ones(n_timestep, dtype=np.float64)
    elif schedule == "jsd":
        betas = 1.0 / np.linspace(n_timestep, 1, n_timestep, dtype=np.float64)
    elif schedule == "cosine":
        timesteps = (torch.arange(n_timestep + 1, dtype=torch.float64) / n_timestep + cosine_s)
        alphas = timesteps / (1 + cosine_s) * math.pi / 2
        alphas = torch.cos(alphas).pow(2)
        alphas = alphas / alphas[0]
        betas = 1 - alphas[1:] / alphas[:-1]
        betas = betas.clamp(max=0.999)
    else:
        raise NotImplementedError(schedule)
    return betas


def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


class SoftMaskPredictor(nn.Module):
    def __init__(self, in_channels=3, base_channels=32):
        super().__init__()
        c = int(base_channels)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, c, 3, padding=1),
            nn.GroupNorm(8, c),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c * 2, 3, stride=2, padding=1),
            nn.GroupNorm(8, c * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(c * 2, c * 2, 3, padding=1),
            nn.GroupNorm(8, c * 2),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(c * 2, c, 4, stride=2, padding=1),
            nn.GroupNorm(8, c),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, 1, 1),
        )

    def forward(self, corrupted):
        return self.net(corrupted)


class GaussianDiffusion(nn.Module):
    def __init__(
            self,
            denoise_fn,
            image_size,
            sampling_timesteps=None,
            ddim_sampling_eta=0.0,
            channels=3,
            loss_type="l1",
            conditional=True,
            schedule_opt=None,
            single_stage_opt=None,
            recognition_opt=None,
    ):
        super().__init__()
        self.channels = channels
        self.image_size = image_size
        self.denoise_fn = denoise_fn
        self.loss_type = loss_type
        self.conditional = conditional
        self.sampling_timesteps = sampling_timesteps
        self.ddim_sampling_eta = ddim_sampling_eta

        # Single-stage aux config
        single_stage_opt = single_stage_opt or {}
        self.single_stage = bool(single_stage_opt.get("enabled", False))
        self.aux_text = bool(single_stage_opt.get("aux_text", False))
        self.aux_soft = bool(single_stage_opt.get("aux_soft", False))
        self.lambda_text = float(single_stage_opt.get("lambda_text", 0.0))
        self.lambda_soft = float(single_stage_opt.get("lambda_soft", 0.0))
        self.lambda_ocr = float(single_stage_opt.get("lambda_ocr", 0.0))
        self.lambda_ocr_base = float(self.lambda_ocr)
        self.lambda_ocr_current = float(self.lambda_ocr)
        self.ocr_warmup_start = int(single_stage_opt.get("ocr_warmup_start", 0))
        self.ocr_warmup_steps = int(single_stage_opt.get("ocr_warmup_steps", 0))
        self.current_step = 0
        self.ocr_unflip_augmented = bool(single_stage_opt.get("ocr_unflip_augmented", False))
        self.aux_multi_scale = bool(single_stage_opt.get("aux_multi_scale", False))
        self.crnn = None  # Set by training script for H3 OCR loss
        self.last_aux = None
        recognition_opt = recognition_opt or {}
        self.recognition_enabled = bool(recognition_opt.get("enabled", False))
        self.recognition_mode = str(recognition_opt.get("mode", "ctc_aux")).lower()
        self.lambda_ctc = float(recognition_opt.get("lambda_ctc", 0.0))
        self.lexicon_cache_store = None
        if self.recognition_mode == "ctc_spatial_condition_lexicon":
            lex_opt = recognition_opt.get("lexicon_condition", {}) or {}
            self.lexicon_cache_split = str(lex_opt.get("cache_split", "train")).lower()
            if self.lexicon_cache_split not in {"train", "val", "test"}:
                raise ValueError("lexicon_condition.cache_split must be train, val, or test")
            cache_path = lex_opt.get(f"{self.lexicon_cache_split}_cache")
            if not cache_path:
                raise ValueError(f"ctc_spatial_condition_lexicon requires lexicon_condition.{self.lexicon_cache_split}_cache")
            expected={k:lex_opt[k] for k in ("teacher_sha256","lexicon_fingerprint","beam_size","top_k","beta","blank_index","normalization") if k in lex_opt}
            manifest_key=f"{self.lexicon_cache_split}_manifest_fingerprint"
            if manifest_key not in lex_opt:
                raise ValueError(f"lexicon_condition requires {manifest_key} for strict cache validation")
            expected.update({"split":self.lexicon_cache_split,"manifest_fingerprint":lex_opt[manifest_key]})
            self.lexicon_cache_mapping_mode = str(lex_opt.get("mapping_mode", "real")).lower()
            self.lexicon_cache_mapping_seed = int(lex_opt.get("mapping_seed", 1234))
            self.lexicon_cache_store=LexiconCacheStore(
                cache_path, expected,
                mapping_mode=self.lexicon_cache_mapping_mode,
                mapping_seed=self.lexicon_cache_mapping_seed,
            )
        self._recognition_shape_logged = False
        if self.recognition_enabled:
            if self.recognition_mode not in {"ctc_aux", "ctc_condition", "ctc_spatial_condition", "ctc_spatial_condition_lexicon"}:
                raise ValueError("Unknown recognition.mode")
            if self.lambda_ctc < 0:
                raise ValueError(f"recognition.lambda_ctc must be non-negative, got {self.lambda_ctc}.")
            if not hasattr(self.denoise_fn, "ctc_head") or self.denoise_fn.ctc_head is None:
                raise ValueError("recognition.enabled requires a registered UNet ctc_head.")
        e2_opt = single_stage_opt.get("e2_residual", {}) or {}
        self.e2_enabled = bool(e2_opt.get("enabled", False))
        self.e2_aux_target_key = str(e2_opt.get("target_key", "aux_edge"))
        self.e2_lambda_aux = float(e2_opt.get("lambda_aux", 0.0))
        self.e2_aux_warmup_start = int(e2_opt.get("warmup_start", e2_opt.get("aux_warmup_start", 0)))
        self.e2_aux_warmup_steps = int(e2_opt.get("warmup_steps", e2_opt.get("aux_warmup_steps", 0)))
        self.e2_aux_l1_weight = float(e2_opt.get("lambda_l1", 0.0))
        self.e2_aux_bce_weight = float(e2_opt.get("lambda_bce", 1.0))
        self.e2_aux_dice_weight = float(e2_opt.get("lambda_dice", 0.2))
        self.e2_final_edge = bool(e2_opt.get("final_edge_loss", False))
        self.e2_edge_l1_weight = float(e2_opt.get("edge_lambda_l1", e2_opt.get("lambda_edge_l1", 1.0)))
        self.e2_edge_bce_weight = float(e2_opt.get("edge_lambda_bce", e2_opt.get("lambda_edge_bce", 0.0)))
        self.e2_edge_dice_weight = float(e2_opt.get("edge_lambda_dice", e2_opt.get("lambda_edge_dice", 0.0)))

        extra_loss_opt = single_stage_opt.get("extra_rec_losses", {}) or {}
        self.extra_ssim_lambda = float(extra_loss_opt.get("lambda_ssim", 0.0))
        self.extra_sobel_lambda = float(extra_loss_opt.get("lambda_sobel", 0.0))
        self.extra_laplacian_lambda = float(extra_loss_opt.get("lambda_laplacian", 0.0))
        self.extra_loss_warmup_start = int(extra_loss_opt.get("warmup_start", 0))
        self.extra_loss_warmup_steps = int(extra_loss_opt.get("warmup_steps", 0))
        self.extra_loss_region_key = str(extra_loss_opt.get("region_key", ""))
        self.extra_loss_region_dilate = int(extra_loss_opt.get("region_dilate", 0))

        text_wrec_opt = single_stage_opt.get("text_weighted_rec", {}) or {}
        self.text_wrec_enabled = bool(text_wrec_opt.get("enabled", False))
        self.text_wrec_alpha = float(text_wrec_opt.get("alpha", 2.0))
        self.text_wrec_beta = float(text_wrec_opt.get("beta", 4.0))
        self.text_wrec_gamma = float(text_wrec_opt.get("gamma", 2.0))
        self.text_wrec_text_key = str(text_wrec_opt.get("text_key", "aux_text"))
        self.text_wrec_occ_key = str(text_wrec_opt.get("occ_text_key", "aux_miss"))
        self.text_wrec_edge_key = str(text_wrec_opt.get("edge_key", "aux_edge"))
        self.text_wrec_edge_dilate = int(text_wrec_opt.get("edge_dilate", 1))

        text_hf_opt = single_stage_opt.get("text_hf_loss", {}) or {}
        self.text_hf_enabled = bool(text_hf_opt.get("enabled", False))
        self.text_hf_lambda = float(text_hf_opt.get("lambda_hf", 0.0))
        self.text_hf_warmup_start = int(text_hf_opt.get("warmup_start", 20000))
        self.text_hf_warmup_steps = int(text_hf_opt.get("warmup_steps", 5000))
        self.text_hf_text_key = str(text_hf_opt.get("text_key", "aux_text"))
        self.text_hf_edge_key = str(text_hf_opt.get("edge_key", "aux_edge"))
        self.text_hf_region_dilate = int(text_hf_opt.get("region_dilate", 1))

        text_gap_opt = single_stage_opt.get("text_gap_loss", {}) or {}
        self.text_gap_enabled = bool(text_gap_opt.get("enabled", False))
        self.text_gap_lambda = float(text_gap_opt.get("lambda_gap", 0.0))
        self.text_gap_warmup_start = int(text_gap_opt.get("warmup_start", 20000))
        self.text_gap_warmup_steps = int(text_gap_opt.get("warmup_steps", 5000))
        self.text_gap_text_key = str(text_gap_opt.get("text_key", "aux_text"))
        self.text_gap_dilate = int(text_gap_opt.get("dilate", 3))

        plain_err_opt = single_stage_opt.get("plain_error_guided", {}) or {}
        self.plain_err_enabled = bool(plain_err_opt.get("enabled", False))
        self.plain_err_lambda = float(plain_err_opt.get("lambda_err", 0.0))
        self.plain_err_alpha = float(plain_err_opt.get("alpha", 1.0))
        self.plain_err_pred_key = str(plain_err_opt.get("plain_pred_key", "plain_pred"))
        self.plain_err_region_key = str(plain_err_opt.get("region_key", "aux_text"))
        self.plain_err_region_dilate = int(plain_err_opt.get("region_dilate", 2))

        pred_soft_opt = single_stage_opt.get("predicted_soft_condition", {}) or {}
        pred_struct_opt = single_stage_opt.get("predicted_structure_condition", {}) or {}
        if pred_struct_opt.get("enabled", False):
            pred_soft_opt = pred_struct_opt
        self.predicted_soft_condition = bool(pred_soft_opt.get("enabled", False))
        self.predicted_structure_head = str(pred_soft_opt.get("head", "soft")).lower()
        self.predicted_structure_target_key = str(
            pred_soft_opt.get("target_key", f"aux_{self.predicted_structure_head}")
        )
        self.predicted_soft_detach = bool(pred_soft_opt.get("detach", False))
        self.predicted_soft_freeze = bool(pred_soft_opt.get("freeze", False))
        self.predicted_soft_source = str(
            pred_soft_opt.get("source", f"predicted_{self.predicted_structure_head}: predicted by P(I_occ)")
        )
        self.predicted_soft_l1_weight = float(pred_soft_opt.get("lambda_l1", 1.0))
        self.predicted_soft_bce_weight = float(pred_soft_opt.get("lambda_bce", 1.0))
        self.predicted_soft_dice_weight = float(pred_soft_opt.get("lambda_dice", 0.0))
        self.predicted_soft_checkpoint = pred_soft_opt.get("resume_state")
        if self.predicted_soft_condition:
            self.soft_predictor = SoftMaskPredictor(
                in_channels=int(pred_soft_opt.get("in_channels", 3)),
                base_channels=int(pred_soft_opt.get("base_channels", 32)),
            )
            if self.predicted_soft_checkpoint:
                self._load_soft_predictor(self.predicted_soft_checkpoint)
            if self.predicted_soft_freeze:
                for p in self.soft_predictor.parameters():
                    p.requires_grad = False
                self.soft_predictor.eval()
        else:
            self.soft_predictor = None

        reliability_opt = single_stage_opt.get("reliability_restoration", {}) or {}
        self.reliability_enabled = bool(reliability_opt.get("enabled", False))
        self.reliability_region_loss = bool(reliability_opt.get("region_loss", False))
        self.reliability_boundary_loss = bool(reliability_opt.get("boundary_loss", False))
        self.reliability_soft_channel_index = int(reliability_opt.get("soft_channel_index", 0))
        self.reliability_soft_value = str(reliability_opt.get("soft_value", "occlusion")).lower()
        self.lambda_vis = float(reliability_opt.get("lambda_vis", 0.5))
        self.lambda_occ = float(reliability_opt.get("lambda_occ", 1.0))
        self.lambda_bnd = float(reliability_opt.get("lambda_bnd", 0.2))

        soft_gate_opt = single_stage_opt.get("soft_residual_gate", {}) or {}
        self.soft_residual_gate_enabled = bool(soft_gate_opt.get("enabled", False))
        self.soft_residual_gate_channel_index = int(soft_gate_opt.get("soft_channel_index", 0))
        self.soft_residual_gate_soft_value = str(soft_gate_opt.get("soft_value", "occlusion")).lower()
        self.soft_residual_gate_scale = float(soft_gate_opt.get("scale", 1.0))
        if self.soft_residual_gate_enabled:
            self.soft_residual_gate_alpha = nn.Parameter(torch.zeros(1, channels, 1, 1))

        if schedule_opt is not None:
            pass

    def _load_soft_predictor(self, path):
        state = torch.load(path, map_location="cpu")
        if isinstance(state, dict):
            for key in ("model_state_dict", "state_dict", "soft_predictor", "soft_predictor_state_dict"):
                if key in state and isinstance(state[key], dict):
                    state = state[key]
                    break
        if isinstance(state, dict) and any(k.startswith("soft_predictor.") for k in state):
            state = {k[len("soft_predictor."):]: v for k, v in state.items() if k.startswith("soft_predictor.")}
        if isinstance(state, dict) and any(k.startswith("module.") for k in state):
            state = {k.removeprefix("module."): v for k, v in state.items()}
        missing, unexpected = self.soft_predictor.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"Loaded soft predictor with missing={len(missing)}, unexpected={len(unexpected)} from {path}")

    def _predict_soft_logits(self, corrupted):
        if self.soft_predictor is None:
            raise ValueError("predicted soft condition requested but soft_predictor is not initialized")
        if self.predicted_soft_freeze:
            self.soft_predictor.eval()
        logits = self.soft_predictor(corrupted)
        if self.predicted_soft_detach:
            logits = logits.detach()
        return logits

    @staticmethod
    def _dice_loss(prob, target, eps=1e-6):
        prob = prob.float()
        target = target.float()
        inter = (prob * target).sum(dim=(1, 2, 3))
        denom = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        return (1.0 - (2.0 * inter + eps) / (denom + eps)).sum()

    def _soft_loss(self, logits, target):
        target = target.float().clamp(0.0, 1.0)
        prob = torch.sigmoid(logits)
        loss = logits.new_tensor(0.0)
        if self.predicted_soft_l1_weight > 0:
            loss = loss + self.predicted_soft_l1_weight * F.l1_loss(prob, target, reduction="sum")
        if self.predicted_soft_bce_weight > 0:
            loss = loss + self.predicted_soft_bce_weight * F.binary_cross_entropy_with_logits(logits, target, reduction="sum")
        if self.predicted_soft_dice_weight > 0:
            loss = loss + self.predicted_soft_dice_weight * self._dice_loss(prob, target)
        return loss

    def _e2_aux_loss(self, logits, target):
        target = target.float().clamp(0.0, 1.0)
        if target.shape[-2:] != logits.shape[-2:]:
            target = F.interpolate(target, size=logits.shape[-2:], mode="bilinear", align_corners=False)
        prob = torch.sigmoid(logits)
        loss = logits.new_tensor(0.0)
        if self.e2_aux_l1_weight > 0:
            loss = loss + self.e2_aux_l1_weight * F.l1_loss(prob, target, reduction="sum")
        if self.e2_aux_bce_weight > 0:
            loss = loss + self.e2_aux_bce_weight * F.binary_cross_entropy_with_logits(logits, target, reduction="sum")
        if self.e2_aux_dice_weight > 0:
            loss = loss + self.e2_aux_dice_weight * self._dice_loss(prob, target)
        return loss

    def set_current_step(self, step):
        self.current_step = int(step)
        if self.lambda_ocr_base <= 0:
            self.lambda_ocr_current = 0.0
        elif self.current_step <= self.ocr_warmup_start:
            self.lambda_ocr_current = 0.0
        elif self.ocr_warmup_steps <= 0:
            self.lambda_ocr_current = self.lambda_ocr_base
        else:
            progress = min(1.0, float(self.current_step - self.ocr_warmup_start + 1) / float(self.ocr_warmup_steps))
            self.lambda_ocr_current = self.lambda_ocr_base * progress
        return self.lambda_ocr_current

    def _warmup_value(self, base, start, steps):
        if base <= 0:
            return 0.0
        if self.current_step <= start:
            return 0.0
        if steps <= 0:
            return float(base)
        progress = min(1.0, float(self.current_step - start + 1) / float(steps))
        return float(base) * progress

    @staticmethod
    def _resize_mask(mask, size):
        mask = mask.float().clamp(0.0, 1.0)
        if mask.shape[-2:] != size:
            mask = F.interpolate(mask, size=size, mode="bilinear", align_corners=False)
        return mask

    @staticmethod
    def _dilate_mask(mask, radius):
        mask = mask.float().clamp(0.0, 1.0)
        radius = int(radius)
        if radius <= 0:
            return mask
        kernel = radius * 2 + 1
        return F.max_pool2d(mask, kernel_size=kernel, stride=1, padding=radius)

    @staticmethod
    def _sobel_mag(x):
        if x.shape[1] == 3:
            gray = x.mean(dim=1, keepdim=True)
        else:
            gray = x
        kx = gray.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        ky = gray.new_tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        dx = F.conv2d(gray, kx, padding=1)
        dy = F.conv2d(gray, ky, padding=1)
        return torch.sqrt(dx * dx + dy * dy + 1e-12)

    @staticmethod
    def _laplacian(x):
        if x.shape[1] == 3:
            gray = x.mean(dim=1, keepdim=True)
        else:
            gray = x
        kernel = gray.new_tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
        return F.conv2d(gray, kernel, padding=1)

    @staticmethod
    def _ssim_map(x, y, window_size=7):
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        pad = int(window_size) // 2
        mu_x = F.avg_pool2d(x, window_size, stride=1, padding=pad)
        mu_y = F.avg_pool2d(y, window_size, stride=1, padding=pad)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sigma_x = F.avg_pool2d(x * x, window_size, stride=1, padding=pad) - mu_x2
        sigma_y = F.avg_pool2d(y * y, window_size, stride=1, padding=pad) - mu_y2
        sigma_xy = F.avg_pool2d(x * y, window_size, stride=1, padding=pad) - mu_xy
        return ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sigma_x + sigma_y + c2) + 1e-8)

    def _extra_region(self, x_in, size, ref):
        if not self.extra_loss_region_key:
            return None
        if self.extra_loss_region_key not in x_in:
            return None
        region = self._resize_mask(x_in[self.extra_loss_region_key], size)
        region = self._dilate_mask(region, self.extra_loss_region_dilate)
        return region.clamp(0.0, 1.0)

    def _ssim_rec_loss(self, pred, target, x_in):
        pred01 = ((pred + 1.0) * 0.5).clamp(0.0, 1.0)
        target01 = ((target + 1.0) * 0.5).clamp(0.0, 1.0)
        loss_map = (1.0 - self._ssim_map(pred01, target01)).clamp_min(0.0)
        region = self._extra_region(x_in, target.shape[-2:], target)
        if region is not None:
            denom = (region.sum() * pred.shape[1]).clamp_min(1.0)
            return (loss_map * region).sum() / denom * pred.numel()
        return loss_map.mean() * pred.numel()

    def _sobel_rec_loss(self, pred, target, x_in):
        pred_grad = self._sobel_mag(((pred + 1.0) * 0.5).clamp(0.0, 1.0))
        target_grad = self._sobel_mag(((target + 1.0) * 0.5).clamp(0.0, 1.0))
        diff = torch.abs(pred_grad - target_grad)
        region = self._extra_region(x_in, target.shape[-2:], target)
        if region is not None:
            return (diff * region).sum() / region.sum().clamp_min(1.0) * pred.numel()
        return diff.mean() * pred.numel()

    def _laplacian_rec_loss(self, pred, target, x_in):
        pred_lap = self._laplacian(((pred + 1.0) * 0.5).clamp(0.0, 1.0))
        target_lap = self._laplacian(((target + 1.0) * 0.5).clamp(0.0, 1.0))
        diff = torch.abs(pred_lap - target_lap)
        region = self._extra_region(x_in, target.shape[-2:], target)
        if region is not None:
            return (diff * region).sum() / region.sum().clamp_min(1.0) * pred.numel()
        return diff.mean() * pred.numel()

    def _mask_or_zero(self, x_in, key, size, ref):
        if key not in x_in:
            return ref.new_zeros((ref.shape[0], 1, size[0], size[1]))
        return self._resize_mask(x_in[key], size)

    def _weighted_rec_loss(self, pred, target, x_in):
        size = target.shape[-2:]
        text = self._mask_or_zero(x_in, self.text_wrec_text_key, size, target)
        occ_text = self._mask_or_zero(x_in, self.text_wrec_occ_key, size, target)
        edge = self._mask_or_zero(x_in, self.text_wrec_edge_key, size, target)
        edge = self._dilate_mask(edge, self.text_wrec_edge_dilate)
        weight = 1.0 + self.text_wrec_alpha * text + self.text_wrec_beta * occ_text + self.text_wrec_gamma * edge
        abs_err = torch.abs(pred - target)
        denom = (weight.sum() * pred.shape[1]).clamp_min(1.0)
        return (weight * abs_err).sum() / denom * pred.numel()

    def _hf_region(self, x_in, size, ref):
        text = self._mask_or_zero(x_in, self.text_hf_text_key, size, ref)
        edge = self._mask_or_zero(x_in, self.text_hf_edge_key, size, ref)
        region = torch.maximum(text, self._dilate_mask(edge, self.text_hf_region_dilate))
        return region.clamp(0.0, 1.0)

    def _text_hf_loss(self, pred, target, x_in):
        size = target.shape[-2:]
        region = self._hf_region(x_in, size, target)
        pred_grad = self._sobel_mag((pred + 1.0) * 0.5)
        target_grad = self._sobel_mag((target + 1.0) * 0.5)
        denom = region.sum().clamp_min(1.0)
        return (region * torch.abs(pred_grad - target_grad)).sum() / denom * pred.numel()

    def _text_gap_loss(self, pred, x_in):
        size = pred.shape[-2:]
        text = self._mask_or_zero(x_in, self.text_gap_text_key, size, pred)
        text = text.clamp(0.0, 1.0)
        gap = (self._dilate_mask(text, self.text_gap_dilate) - text).clamp(0.0, 1.0)
        pred_grad = self._sobel_mag((pred + 1.0) * 0.5)
        denom = gap.sum().clamp_min(1.0)
        return (gap * pred_grad).sum() / denom * pred.numel()

    def _plain_error_guided_loss(self, pred, target, x_in):
        if self.plain_err_pred_key not in x_in:
            raise ValueError(
                f"plain_error_guided loss requires {self.plain_err_pred_key} from the training script"
            )
        plain = x_in[self.plain_err_pred_key].detach()
        if plain.shape[-2:] != target.shape[-2:]:
            plain = F.interpolate(plain, size=target.shape[-2:], mode="bilinear", align_corners=False)

        rec_err = torch.abs(target - plain).mean(dim=1, keepdim=True)
        gt_grad = self._sobel_mag((target + 1.0) * 0.5)
        plain_grad = self._sobel_mag((plain + 1.0) * 0.5)
        err = rec_err + self.plain_err_alpha * torch.abs(gt_grad - plain_grad)

        if self.plain_err_region_key in x_in:
            region = self._resize_mask(x_in[self.plain_err_region_key], target.shape[-2:])
            region = self._dilate_mask(region, self.plain_err_region_dilate)
            err = err * region

        err_mean = err.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
        weight = (err / err_mean).detach()
        return (weight * torch.abs(pred - target)).sum()

    @staticmethod
    def _edge_logits_from_image(x):
        gray = x.mean(dim=1, keepdim=True)
        dx = F.pad(torch.abs(gray[:, :, :, 1:] - gray[:, :, :, :-1]), (0, 1, 0, 0))
        dy = F.pad(torch.abs(gray[:, :, 1:, :] - gray[:, :, :-1, :]), (0, 0, 0, 1))
        edge = (dx + dy).clamp(0.0, 1.0)
        return edge * 12.0 - 6.0

    def _final_edge_loss(self, pred, target):
        target = target.float().clamp(0.0, 1.0)
        logits = self._edge_logits_from_image((pred + 1.0) * 0.5)
        if target.shape[-2:] != logits.shape[-2:]:
            target = F.interpolate(target, size=logits.shape[-2:], mode="bilinear", align_corners=False)
        prob = torch.sigmoid(logits)
        loss = logits.new_tensor(0.0)
        if self.e2_edge_l1_weight > 0:
            loss = loss + self.e2_edge_l1_weight * F.l1_loss(prob, target, reduction="sum")
        if self.e2_edge_bce_weight > 0:
            loss = loss + self.e2_edge_bce_weight * F.binary_cross_entropy_with_logits(logits, target, reduction="sum")
        if self.e2_edge_dice_weight > 0:
            loss = loss + self.e2_edge_dice_weight * self._dice_loss(prob, target)
        return loss

    def _build_predicted_soft_condition(self, corrupted):
        logits = self._predict_soft_logits(corrupted)
        soft = torch.sigmoid(logits).clamp(0.0, 1.0)
        structure = soft * 2.0 - 1.0
        self.last_aux = {
            "structure_logits": logits,
            "structure_hat": soft,
            f"{self.predicted_structure_head}_logits": logits,
            f"{self.predicted_structure_head}_hat": soft,
            "soft_logits": logits,
            "soft_hat": soft,
            "structure_head": self.predicted_structure_head,
            "condition_source": self.predicted_soft_source,
        }
        return torch.cat([corrupted, structure], dim=1), logits, soft

    def _condition_for_sampling(self, x_in):
        semantic_emb = None
        control_condition = None
        if isinstance(x_in, dict):
            semantic_emb = x_in.get("cond_emb")
            control_condition = x_in.get("control_condition")
            x_in = x_in.get("input", x_in.get("corrupted"))
        if self.predicted_soft_condition:
            if x_in.shape[1] != 3:
                raise ValueError(
                    f"predicted {self.predicted_structure_head} eval expects corrupted image only, "
                    f"got {x_in.shape[1]} channels"
                )
            x_in, _, _ = self._build_predicted_soft_condition(x_in)
        return x_in, semantic_emb, control_condition

    def set_loss(self, device):
        if self.loss_type == "l1":
            self.loss_func = nn.L1Loss(reduction="sum").to(device)
        elif self.loss_type == "l2":
            self.loss_func = nn.MSELoss(reduction="sum").to(device)
        else:
            raise NotImplementedError()

    def set_new_noise_schedule(self, schedule_opt, device):
        to_torch = partial(torch.tensor, dtype=torch.float32, device=device)

        betas = make_beta_schedule(
            schedule=schedule_opt["schedule"],
            n_timestep=schedule_opt["n_timestep"],
            linear_start=schedule_opt["linear_start"],
            linear_end=schedule_opt["linear_end"])

        betas = betas.detach().cpu().numpy() if isinstance(betas, torch.Tensor) else betas
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])
        self.sqrt_alphas_cumprod_prev = np.sqrt(np.append(1.0, alphas_cumprod))

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.register_buffer("betas", to_torch(betas))
        self.register_buffer("alphas_cumprod", to_torch(alphas_cumprod))
        self.register_buffer("alphas_cumprod_prev", to_torch(alphas_cumprod_prev))

        self.register_buffer("sqrt_alphas_cumprod", to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", to_torch(np.sqrt(1.0 - alphas_cumprod)))
        self.register_buffer("log_one_minus_alphas_cumprod", to_torch(np.log(1.0 - alphas_cumprod)))
        self.register_buffer("sqrt_recip_alphas_cumprod", to_torch(np.sqrt(1.0 / alphas_cumprod)))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", to_torch(np.sqrt(1.0 / alphas_cumprod - 1)))

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", to_torch(posterior_variance))
        self.register_buffer("posterior_log_variance_clipped", to_torch(np.log(np.maximum(posterior_variance, 1e-20))))
        self.register_buffer("posterior_mean_coef1",
                             to_torch(betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)))
        self.register_buffer("posterior_mean_coef2",
                             to_torch((1.0 - alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - alphas_cumprod)))

    def predict_noise_from_start(self, x_t, t, x0):
        s = self.sqrt_recip_alphas_cumprod[t].view(-1, 1, 1, 1)
        m = self.sqrt_recipm1_alphas_cumprod[t].view(-1, 1, 1, 1)
        return (s * x_t - x0) / m

    def predict_start_from_noise(self, x_t, t, noise):
        s = self.sqrt_recip_alphas_cumprod[t].view(-1, 1, 1, 1)
        m = self.sqrt_recipm1_alphas_cumprod[t].view(-1, 1, 1, 1)
        return s * x_t - m * noise

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = self.posterior_mean_coef1[t] * x_start + self.posterior_mean_coef2[t] * x_t
        posterior_log_variance_clipped = self.posterior_log_variance_clipped[t]
        return posterior_mean, posterior_log_variance_clipped

    def p_mean_variance(self, x, t, clip_denoised: bool, condition_x=None, semantic_emb=None, control_condition=None):
        batch_size = x.shape[0]
        noise_level = torch.FloatTensor([self.sqrt_alphas_cumprod_prev[t + 1]]).repeat(batch_size, 1).to(x.device)
        if condition_x is not None:
            x_recon = self._denoise(torch.cat([condition_x, x], dim=1), noise_level,
                                    semantic_emb=semantic_emb, control_condition=control_condition)
            x_recon = self._apply_trust_fusion(x_recon, condition_x)
            x_recon = self._apply_soft_residual_gate(x_recon, condition_x)
        else:
            x_recon = self.denoise_fn(x, noise_level)
        if clip_denoised:
            x_recon.clamp_(-1.0, 1.0)

        model_mean, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_log_variance

    @torch.no_grad()
    def p_sample(self, x, t, clip_denoised=True, condition_x=None, semantic_emb=None, control_condition=None):
        model_mean, model_log_variance = self.p_mean_variance(
            x=x, t=t, clip_denoised=clip_denoised, condition_x=condition_x,
            semantic_emb=semantic_emb, control_condition=control_condition)
        noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
        return model_mean + noise * (0.5 * model_log_variance).exp()

    @torch.no_grad()
    def p_sample_loop(self, x_in, continous=False):
        device = self.betas.device
        semantic_emb = x_in.get("cond_emb") if isinstance(x_in, dict) else None
        control_condition = x_in.get("control_condition") if isinstance(x_in, dict) else None
        sample_inter = (1 | (self.num_timesteps // 10))
        if not self.conditional:
            shape = x_in
            img = torch.randn(shape, device=device)
            ret_img = img
            for i in tqdm(reversed(range(0, self.num_timesteps)), desc="sampling loop time step", total=self.num_timesteps):
                img = self.p_sample(img, i)
                if i % sample_inter == 0:
                    ret_img = torch.cat([ret_img, img], dim=0)
        else:
            x = x_in.get("input", x_in.get("corrupted")) if isinstance(x_in, dict) else x_in
            N, _, H, W = x.shape
            shape = (N, 3, H, W)
            img = torch.randn(shape, device=device)
            ret_img = x[:, :3, :, :]
            for i in tqdm(reversed(range(0, self.num_timesteps)), desc="sampling loop time step",
                          total=self.num_timesteps):
                img = self.p_sample(img, i, condition_x=x, semantic_emb=semantic_emb,
                                    control_condition=control_condition)
                if i % sample_inter == 0:
                    ret_img = torch.cat([ret_img, img], dim=0)
        if continous:
            return ret_img
        else:
            return ret_img[-1]

    def _denoise(self, x, noise_level, semantic_emb=None, return_aux=False, trust_map=None,
                 control_condition=None, recognition_targets=None, recognition_target_lengths=None, lexicon_cache=None):
        # Recognition arguments are understood only by the auxiliary UNet.  In
        # particular, the VeRD ControlNet receives ``control_condition`` but
        # does not accept any CTC-specific keyword arguments.
        recognition_kwargs = {}
        if self.recognition_enabled:
            recognition_kwargs = {
                'return_aux': return_aux,
                'recognition_targets': recognition_targets,
                'recognition_target_lengths': recognition_target_lengths,
                'lexicon_cache': lexicon_cache,
            }
        if semantic_emb is None and trust_map is None and control_condition is None:
            try:
                return self.denoise_fn(x, noise_level, **recognition_kwargs)
            except TypeError:
                return self.denoise_fn(x, noise_level)
        kwargs = {}
        if semantic_emb is not None:
            kwargs['semantic_emb'] = semantic_emb
        if trust_map is not None:
            kwargs['trust_map'] = trust_map
        if control_condition is not None:
            kwargs['control_condition'] = control_condition
        kwargs.update(recognition_kwargs)
        return self.denoise_fn(x, noise_level, **kwargs)

    def _extract_reliability(self, x_in):
        if not self.reliability_enabled:
            return None
        if isinstance(x_in, dict):
            corrupted = x_in.get("corrupted")
            structure = x_in.get("structure")
            if structure is None:
                inp = x_in.get("input")
                if inp is not None and inp.shape[1] > 3 + self.reliability_soft_channel_index:
                    structure = inp[:, 3:, :, :]
        else:
            corrupted = x_in[:, :3, :, :]
            structure = x_in[:, 3:, :, :] if x_in.shape[1] > 3 else None
        if structure is None:
            raise ValueError("Reliability restoration requires a structure/softmask channel.")
        if self.reliability_soft_channel_index >= structure.shape[1]:
            raise ValueError(
                f"soft_channel_index={self.reliability_soft_channel_index} is outside "
                f"structure channels={structure.shape[1]}"
            )
        soft = structure[:, self.reliability_soft_channel_index:self.reliability_soft_channel_index + 1]
        soft = ((soft + 1.0) * 0.5).clamp(0.0, 1.0)
        if self.reliability_soft_value in ("visible", "visibility", "reliability", "trust"):
            reliability = soft
        elif self.reliability_soft_value in ("occlusion", "occluded", "mask", "遮挡"):
            reliability = 1.0 - soft
        else:
            raise ValueError(f"Unknown reliability soft_value: {self.reliability_soft_value}")
        return reliability.clamp(0.0, 1.0)

    def _extract_soft_residual_gate_mask(self, x_in):
        if not self.soft_residual_gate_enabled:
            return None
        if isinstance(x_in, dict):
            structure = x_in.get("structure")
            if structure is None:
                inp = x_in.get("input")
                if inp is not None and inp.shape[1] > 3 + self.soft_residual_gate_channel_index:
                    structure = inp[:, 3:, :, :]
        else:
            structure = x_in[:, 3:, :, :] if x_in.shape[1] > 3 else None
        if structure is None:
            raise ValueError("Soft residual gate requires a structure/softmask channel.")
        if self.soft_residual_gate_channel_index >= structure.shape[1]:
            raise ValueError(
                f"soft_channel_index={self.soft_residual_gate_channel_index} is outside "
                f"structure channels={structure.shape[1]}"
            )
        soft = structure[:, self.soft_residual_gate_channel_index:self.soft_residual_gate_channel_index + 1]
        soft = ((soft + 1.0) * 0.5).clamp(0.0, 1.0)
        if self.soft_residual_gate_soft_value in ("occlusion", "occluded", "mask", "遮挡"):
            return soft
        if self.soft_residual_gate_soft_value in ("visible", "visibility", "reliability", "trust"):
            return 1.0 - soft
        raise ValueError(f"Unknown soft_residual_gate soft_value: {self.soft_residual_gate_soft_value}")

    def _apply_soft_residual_gate(self, reconstruction, x_in):
        if not self.soft_residual_gate_enabled:
            return reconstruction
        corrupted = x_in["corrupted"] if isinstance(x_in, dict) else x_in[:, :3, :, :]
        mask = self._extract_soft_residual_gate_mask(x_in)
        if mask.shape[-2:] != reconstruction.shape[-2:]:
            mask = F.interpolate(mask, size=reconstruction.shape[-2:], mode="bilinear", align_corners=False)
        alpha = torch.tanh(self.soft_residual_gate_alpha) * self.soft_residual_gate_scale
        return reconstruction + alpha * mask * (reconstruction - corrupted)

    def _unflip_for_ocr(self, pred, target, x_in):
        if not self.ocr_unflip_augmented:
            return pred, target
        flip_w = x_in.get("flip_w") if isinstance(x_in, dict) else None
        flip_h = x_in.get("flip_h") if isinstance(x_in, dict) else None
        if flip_w is None and flip_h is None:
            return pred, target

        flip_w = torch.zeros(pred.shape[0], dtype=torch.bool, device=pred.device) if flip_w is None else flip_w.to(pred.device).bool().view(-1)
        flip_h = torch.zeros(pred.shape[0], dtype=torch.bool, device=pred.device) if flip_h is None else flip_h.to(pred.device).bool().view(-1)
        if not (flip_w.any() or flip_h.any()):
            return pred, target

        pred_out = []
        target_out = []
        for i in range(pred.shape[0]):
            p = pred[i:i + 1]
            t = target[i:i + 1]
            if flip_w[i]:
                p = torch.flip(p, dims=[3])
                t = torch.flip(t, dims=[3])
            if flip_h[i]:
                p = torch.flip(p, dims=[2])
                t = torch.flip(t, dims=[2])
            pred_out.append(p)
            target_out.append(t)
        return torch.cat(pred_out, dim=0), torch.cat(target_out, dim=0)

    def _apply_trust_fusion(self, reconstruction, x_in):
        if not self.reliability_enabled:
            return reconstruction
        corrupted = x_in["corrupted"] if isinstance(x_in, dict) else x_in[:, :3, :, :]
        reliability = self._extract_reliability(x_in)
        if reliability.shape[-2:] != reconstruction.shape[-2:]:
            reliability = F.interpolate(reliability, size=reconstruction.shape[-2:], mode="bilinear", align_corners=False)
        return reliability * corrupted + (1.0 - reliability) * reconstruction

    @staticmethod
    def _grad_mag(x):
        dx = F.pad(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]), (0, 1, 0, 0))
        dy = F.pad(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]), (0, 0, 0, 1))
        return dx + dy

    def _boundary_weight(self, reliability):
        return self._grad_mag(reliability).clamp(0.0, 1.0)

    def _apply_lexicon_diagnostic(self, cache):
        """Apply inference-only causal interventions to a batch cache.

        This method is deliberately outside the learned modules: it never
        mutates checkpoint parameters or the CPU-resident cache store.
        """
        mode = getattr(self, "lexicon_diagnostic_mode", None)
        if cache is None or mode in (None, "normal", "lexicon_off", "lexicon_gate_zero", "visual_off"):
            return cache
        altered = dict(cache)
        if mode == "confidence_zero":
            altered["lexicon_confidence"] = torch.zeros_like(cache["lexicon_confidence"])
        elif mode == "confidence_one":
            confidence = cache["lexicon_confidence"].clone()
            confidence[~cache["fallback_used"]] = 1.0
            altered["lexicon_confidence"] = confidence
        elif mode == "shuffled_cache":
            # A deterministic global permutation is supplied by the evaluator
            # through each batch's sample-index lookup; this local permutation
            # preserves the batch distribution while breaking correspondence.
            generator = torch.Generator(device=cache["sample_index"].device)
            generator.manual_seed(int(getattr(self, "lexicon_diagnostic_seed", 1234)) + int(cache["sample_index"].sum().item()))
            perm = torch.randperm(cache["sample_index"].shape[0], device=cache["sample_index"].device, generator=generator)
            for key in ("char_marginals", "char_entropy", "char_valid_mask", "lexicon_confidence", "fallback_used"):
                altered[key] = cache[key].index_select(0, perm)
        elif mode == "reversed_sequence":
            altered["reverse_valid_sequence"] = True
        else:
            raise ValueError(f"Unknown lexicon diagnostic mode: {mode}")
        return altered

    def ddim_sample(self, x_in, semantic_emb=None):
        lexicon_cache = None
        if isinstance(x_in, dict):
            semantic_emb = x_in.get("cond_emb", semantic_emb)
            if self.lexicon_cache_store is not None:
                sample_index = x_in.get("sample_index")
                if sample_index is None:
                    raise ValueError("lexicon-conditioned sampling requires sample_index")
                lexicon_cache = self.lexicon_cache_store.lookup(sample_index, self.betas.device)
                lexicon_cache = self._apply_lexicon_diagnostic(lexicon_cache)
        x_in, pred_semantic_emb, control_condition = self._condition_for_sampling(x_in)
        semantic_emb = pred_semantic_emb if pred_semantic_emb is not None else semantic_emb
        batch_size, device, total_timesteps, sampling_timesteps, eta = (
            x_in.shape[0], self.betas.device, self.num_timesteps, self.sampling_timesteps, self.ddim_sampling_eta)
        sample_inter = (1 | (self.sampling_timesteps // 10))
        times = torch.linspace(-1, total_timesteps - 1, steps=sampling_timesteps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))
        N, _, H, W = x_in.shape
        shape = (N, 3, H, W)
        img = torch.randn(shape, device=device)
        imgs = []

        x_start = None
        i = 0

        for time, time_next in time_pairs:
            time_cond = torch.full((batch_size,), time, device=device, dtype=torch.long)
            time_idx = (time_cond + 1).cpu()
            noise_level = torch.from_numpy(np.atleast_1d(self.sqrt_alphas_cumprod_prev[time_idx])).float().unsqueeze(1).to(x_in.device)
            x_start = self._denoise(torch.cat([x_in, img], dim=1), noise_level,
                                    semantic_emb=semantic_emb, control_condition=control_condition,
                                    lexicon_cache=lexicon_cache)
            x_start = self._apply_trust_fusion(x_start, x_in)
            x_start = self._apply_soft_residual_gate(x_start, x_in)
            pred_noise = self.predict_noise_from_start(img, time_cond, x_start)

            if time_next < 0:
                img = x_start
                imgs.append(img)
                continue

            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]

            sigma = eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c = (1 - alpha_next - sigma ** 2).sqrt()

            noise = torch.randn_like(img)

            img = x_start * alpha_next.sqrt() + c * pred_noise + sigma * noise

            if i % sample_inter == 0:
                imgs.append(img)
            i += 1

        return imgs[-1]


    @torch.no_grad()
    def super_resolution_ddpm(self, x_in):
        x_in, semantic_emb, control_condition = self._condition_for_sampling(x_in)
        N, _, H, W = x_in.shape
        shape = (N, 3, H, W)
        device = self.betas.device
        img = torch.randn(shape, device=device)
        # Use p_sample (proper DDPM posterior) at subsampled timesteps
        for i in reversed(range(0, self.num_timesteps, self.num_timesteps // self.sampling_timesteps)):
            img = self.p_sample(img, i, condition_x=x_in, semantic_emb=semantic_emb,
                                control_condition=control_condition)
        return img

    @torch.no_grad()
    def sample(self, batch_size=1, continous=False):
        image_size = self.image_size
        channels = self.channels
        return self.p_sample_loop((batch_size, channels, image_size[0], image_size[1]), continous)

    @torch.no_grad()
    def super_resolution(self, x_in, sample_method="DDIM"):
        if sample_method == "DDPM":
            return self.super_resolution_ddpm(x_in)
        return self.ddim_sample(x_in) if sample_method == "DDIM" else self.p_sample_loop(x_in, continous=False)

    def q_sample(self, x_start, continuous_sqrt_alpha_cumprod, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        return (continuous_sqrt_alpha_cumprod * x_start + (1 - continuous_sqrt_alpha_cumprod ** 2).sqrt() * noise)

    def p_losses(self, x_in, noise=None):
        x_start = x_in["gt"]
        [b, c, h, w] = x_start.shape
        t = np.random.randint(1, self.num_timesteps + 1)
        continuous_sqrt_alpha_cumprod = torch.FloatTensor(np.random.uniform(
            self.sqrt_alphas_cumprod_prev[t - 1],
            self.sqrt_alphas_cumprod_prev[t],
            size=b
        )).to(x_start.device)
        continuous_sqrt_alpha_cumprod = continuous_sqrt_alpha_cumprod.view(b, -1)

        noise = default(noise, lambda: torch.randn_like(x_start))
        x_noisy = self.q_sample(x_start=x_start,
                                continuous_sqrt_alpha_cumprod=continuous_sqrt_alpha_cumprod.view(-1, 1, 1, 1), noise=noise)

        targets = None
        target_lengths = None
        texts = None
        if self.recognition_enabled:
            texts = x_in.get("text") if isinstance(x_in, dict) else None
            if texts is None or not isinstance(texts, (list, tuple)) or len(texts) != b:
                raise ValueError(f"CTC training expects batch['text'] as list[str] of length {b}.")
            targets, target_lengths = encode_batch(texts)
            targets = targets.to(x_start.device)
            target_lengths = target_lengths.to(x_start.device)
        lexicon_cache = None
        if self.lexicon_cache_store is not None:
            if not isinstance(x_in,dict) or "sample_index" not in x_in: raise ValueError("lexicon condition requires batch sample_index")
            lexicon_cache=self.lexicon_cache_store.lookup(x_in["sample_index"],x_start.device)

        if not self.conditional:
            x_recon = self.denoise_fn(x_noisy, continuous_sqrt_alpha_cumprod)
        else:
            cond_emb = x_in.get("cond_emb")
            if self.single_stage:
                denoise_input = torch.cat([x_in["corrupted"], x_noisy], dim=1)
            elif self.predicted_soft_condition:
                condition_x, soft_logits, soft_hat = self._build_predicted_soft_condition(x_in["corrupted"])
                denoise_input = torch.cat([condition_x, x_noisy], dim=1)
            else:
                denoise_input = torch.cat([x_in["corrupted"], x_in["structure"], x_noisy], dim=1)

            out = self._denoise(
                denoise_input,
                continuous_sqrt_alpha_cumprod,
                semantic_emb=cond_emb,
                return_aux=(self.aux_text or self.aux_soft or self.e2_enabled or self.recognition_enabled),
                trust_map=x_in.get('trust_map'),
                control_condition=x_in.get("control_condition"),
                recognition_targets=targets,
                recognition_target_lengths=target_lengths,
                lexicon_cache=lexicon_cache,
            )

            if isinstance(out, dict):
                x_rec = out["pred_x0"]
            else:
                x_rec = out

            x_recon = self._apply_trust_fusion(x_rec, x_in)
            x_recon = self._apply_soft_residual_gate(x_recon, x_in)

        if self.text_wrec_enabled:
            diff_loss = self._weighted_rec_loss(x_recon, x_start, x_in)
        else:
            diff_loss = self.loss_func(x_start, x_recon)
        total = diff_loss

        ctc_loss = None
        ctc_metrics = {}
        if self.recognition_enabled:
            if not isinstance(out, dict) or out.get("recognition_feature") is None:
                raise RuntimeError("CTC auxiliary loss requires UNet recognition_feature from encoder_s2.")
            recognition_feature = out["recognition_feature"]
            ctc_out = out.get("ctc_output")
            if ctc_out is None:
                raise RuntimeError("UNet did not return CTC output for the auxiliary loss.")
            ctc_loss = ctc_out["ctc_loss"]
            if ctc_loss is None or not torch.isfinite(ctc_loss):
                raise FloatingPointError(f"CTC loss is non-finite: {ctc_loss}.")
            # diff_loss is a pixel sum and DDPM divides total by x_start.numel()
            # before backward.  Multiplication here makes the final scalar exactly
            # l_diffusion + lambda_ctc * ctc_loss.
            total = total + self.lambda_ctc * ctc_loss * x_start.numel()
            predictions = greedy_decode(ctc_out["posterior"].detach(), ctc_out["input_lengths"])
            targets_norm = [normalize_for_ctc(text) for text in texts]
            ctc_metrics = {
                "ctc_loss": ctc_loss.detach(),
                "lambda_ctc": x_start.new_tensor(self.lambda_ctc),
                "ctc_greedy_cer": x_start.new_tensor(
                    sum(benchmark_cer(pred.upper(), target.upper()) for pred, target in zip(predictions, targets_norm)) / max(b, 1)
                ),
                "ctc_greedy_acc": x_start.new_tensor(
                    sum(exact_match(pred.upper(), target.upper()) for pred, target in zip(predictions, targets_norm)) / max(b, 1)
                ),
                "ctc_entropy_mean": ctc_out["entropy"].detach().mean(),
                "ctc_blank_prob_mean": ctc_out["posterior"].detach()[..., self.denoise_fn.ctc_head.blank_index].mean(),
                "ctc_max_posterior_mean": ctc_out["posterior"].detach().amax(dim=-1).mean(),
                "ctc_target_length_mean": target_lengths.to(x_start.device, dtype=torch.float32).mean(),
                "ctc_input_length_mean": ctc_out["input_lengths"].detach().float().mean(),
                "ctc_feature_channels": x_start.new_tensor(float(recognition_feature.shape[1])),
                "ctc_feature_height": x_start.new_tensor(float(recognition_feature.shape[2])),
                "ctc_feature_width": x_start.new_tensor(float(recognition_feature.shape[3])),
            }
            if self.recognition_mode == "ctc_condition":
                for output_key, metric_key in (
                    ("bottleneck_gate", "bottleneck_condition_gate"),
                    ("decoder_s2_gate", "decoder_s2_condition_gate"),
                    ("bottleneck_delta_norm", "bottleneck_attention_delta_norm"),
                    ("decoder_s2_delta_norm", "decoder_s2_attention_delta_norm"),
                    ("bottleneck_effective_residual_norm", "bottleneck_effective_residual_norm"),
                    ("decoder_s2_effective_residual_norm", "decoder_s2_effective_residual_norm"),
                    ("bottleneck_effective_residual_ratio", "bottleneck_effective_residual_ratio"),
                    ("decoder_s2_effective_residual_ratio", "decoder_s2_effective_residual_ratio"),
                ):
                    if out.get(output_key) is not None:
                        ctc_metrics[metric_key] = out[output_key].detach()
            elif self.recognition_mode in {"ctc_spatial_condition", "ctc_spatial_condition_lexicon"}:
                for output_key in (
                    "bottleneck_spatial_gate", "decoder_s2_spatial_gate", "sequence_condition_norm",
                    "spatial_sequence_feature_input_norm", "spatial_posterior_input_norm", "spatial_entropy_input_norm",
                    "bottleneck_spatial_condition_mean", "bottleneck_spatial_condition_std", "bottleneck_spatial_condition_max",
                    "decoder_s2_spatial_condition_mean", "decoder_s2_spatial_condition_std", "decoder_s2_spatial_condition_max",
                    "bottleneck_spatial_delta_norm", "decoder_s2_spatial_delta_norm",
                    "bottleneck_spatial_effective_residual_norm", "decoder_s2_spatial_effective_residual_norm",
                    "bottleneck_spatial_effective_residual_ratio", "decoder_s2_spatial_effective_residual_ratio",
                ):
                    if out.get(output_key) is not None:
                        ctc_metrics[output_key] = out[output_key].detach()
                if self.recognition_mode == "ctc_spatial_condition_lexicon":
                    for output_key in (
                        "lexicon_reliability_mean", "lexicon_available_ratio", "lexicon_dropout_ratio",
                        "fallback_used_ratio", "lexicon_confidence_mean", "lexicon_sequence_condition_norm",
                        "bottleneck_lexicon_condition_norm", "bottleneck_lexicon_gate",
                        "bottleneck_lexicon_delta_norm", "bottleneck_lexicon_effective_residual_norm",
                        "bottleneck_lexicon_effective_residual_ratio", "decoder_s2_lexicon_gate",
                        "decoder_s2_lexicon_delta_norm", "decoder_s2_lexicon_effective_residual_norm",
                        "decoder_s2_lexicon_effective_residual_ratio",
                    ):
                        if out.get(output_key) is not None:
                            ctc_metrics[output_key] = out[output_key].detach()
            if not self._recognition_shape_logged:
                print(
                    "[CTC aux] encoder_s2 recognition_feature="
                    f"{tuple(recognition_feature.shape)}, logits={tuple(ctc_out['logits'].shape)}"
                )
                self._recognition_shape_logged = True

        text_loss = None
        soft_loss = None
        vis_loss = None
        occ_loss = None
        bnd_loss = None
        e2_aux_loss = None
        e2_edge_loss = None
        hf_loss = None
        gap_loss = None
        plain_err_loss = None
        ssim_loss = None
        sobel_loss = None
        laplacian_loss = None
        lambda_hf_now = self._warmup_value(
            self.text_hf_lambda, self.text_hf_warmup_start, self.text_hf_warmup_steps
        ) if self.text_hf_enabled else 0.0
        lambda_gap_now = self._warmup_value(
            self.text_gap_lambda, self.text_gap_warmup_start, self.text_gap_warmup_steps
        ) if self.text_gap_enabled else 0.0
        lambda_ssim_now = self._warmup_value(
            self.extra_ssim_lambda, self.extra_loss_warmup_start, self.extra_loss_warmup_steps
        )
        lambda_sobel_now = self._warmup_value(
            self.extra_sobel_lambda, self.extra_loss_warmup_start, self.extra_loss_warmup_steps
        )
        lambda_laplacian_now = self._warmup_value(
            self.extra_laplacian_lambda, self.extra_loss_warmup_start, self.extra_loss_warmup_steps
        )

        if lambda_hf_now > 0:
            hf_loss = self._text_hf_loss(x_recon, x_start, x_in)
            total = total + lambda_hf_now * hf_loss
        if lambda_gap_now > 0:
            gap_loss = self._text_gap_loss(x_recon, x_in)
            total = total + lambda_gap_now * gap_loss
        if lambda_ssim_now > 0:
            ssim_loss = self._ssim_rec_loss(x_recon, x_start, x_in)
            total = total + lambda_ssim_now * ssim_loss
        if lambda_sobel_now > 0:
            sobel_loss = self._sobel_rec_loss(x_recon, x_start, x_in)
            total = total + lambda_sobel_now * sobel_loss
        if lambda_laplacian_now > 0:
            laplacian_loss = self._laplacian_rec_loss(x_recon, x_start, x_in)
            total = total + lambda_laplacian_now * laplacian_loss
        if self.plain_err_enabled and self.plain_err_lambda > 0:
            plain_err_loss = self._plain_error_guided_loss(x_recon, x_start, x_in)
            total = total + self.plain_err_lambda * plain_err_loss

        if self.reliability_enabled:
            reliability = self._extract_reliability(x_in)
            corrupted = x_in["corrupted"]
            if self.reliability_region_loss:
                vis_loss = (reliability * torch.abs(x_recon - corrupted)).sum()
                occ_loss = ((1.0 - reliability) * torch.abs(x_recon - x_start)).sum()
                total = total + self.lambda_vis * vis_loss + self.lambda_occ * occ_loss
            if self.reliability_boundary_loss:
                boundary = self._boundary_weight(reliability)
                bnd_loss = (boundary * torch.abs(self._grad_mag(x_recon) - self._grad_mag(x_start))).sum()
                total = total + self.lambda_bnd * bnd_loss

        if self.aux_text and self.lambda_text > 0:
            if self.aux_multi_scale and isinstance(out["aux_text_logits"], list):
                text_loss = 0
                for aux_text_logits in out["aux_text_logits"]:
                    aux_text_logits_up = F.interpolate(aux_text_logits, size=x_in["aux_text"].shape[-2:],
                                                       mode="bilinear", align_corners=False)
                    text_loss = text_loss + F.binary_cross_entropy_with_logits(
                        aux_text_logits_up, x_in["aux_text"].float(), reduction="sum")
            else:
                text_loss = F.binary_cross_entropy_with_logits(
                    out["aux_text_logits"], x_in["aux_text"].float(), reduction="sum")
            total = total + self.lambda_text * text_loss

        if self.predicted_soft_condition and self.lambda_soft > 0:
            target_key = self.predicted_structure_target_key
            if target_key not in x_in:
                raise ValueError(
                    f"predicted_structure_condition training requires {target_key} target for loss supervision"
                )
            soft_loss = self._soft_loss(soft_logits, x_in[target_key])
            total = total + self.lambda_soft * soft_loss
        elif self.aux_soft and self.lambda_soft > 0:
            if self.aux_multi_scale and isinstance(out["aux_soft"], list):
                soft_loss = 0
                for aux_soft_pred in out["aux_soft"]:
                    aux_soft_pred_up = F.interpolate(aux_soft_pred, size=x_in["aux_soft"].shape[-2:],
                                                     mode="bilinear", align_corners=False)
                    soft_loss = soft_loss + F.l1_loss(aux_soft_pred_up, x_in["aux_soft"].float(), reduction="sum")
            else:
                soft_loss = F.l1_loss(out["aux_soft"], x_in["aux_soft"].float(), reduction="sum")
            total = total + self.lambda_soft * soft_loss

        lambda_e2_aux_now = self._warmup_value(
            self.e2_lambda_aux, self.e2_aux_warmup_start, self.e2_aux_warmup_steps
        )

        if self.e2_enabled and lambda_e2_aux_now > 0 and not self.e2_final_edge:
            if not isinstance(out, dict) or out.get("e2_aux_logits") is None:
                raise ValueError("E2 residual aux loss requires e2_aux_logits from the UNet")
            if self.e2_aux_target_key not in x_in:
                raise ValueError(
                    f"E2 residual aux loss requires {self.e2_aux_target_key} target for training supervision"
                )
            e2_aux_loss = self._e2_aux_loss(out["e2_aux_logits"], x_in[self.e2_aux_target_key])
            total = total + lambda_e2_aux_now * e2_aux_loss

        if self.e2_enabled and self.e2_final_edge and lambda_e2_aux_now > 0:
            if self.e2_aux_target_key not in x_in:
                raise ValueError(
                    f"E2 final edge loss requires {self.e2_aux_target_key} target for training supervision"
                )
            e2_edge_loss = self._final_edge_loss(x_recon, x_in[self.e2_aux_target_key])
            total = total + lambda_e2_aux_now * e2_edge_loss

        # H3: OCR consistency loss
        ocr_loss = None
        lambda_ocr_now = float(getattr(self, "lambda_ocr_current", self.lambda_ocr))
        if lambda_ocr_now > 0 and self.crnn is not None:
            # pred_x0 is in [-1, 1], convert to [0, 1] for CRNN
            x_recon_ocr, x_start_ocr = self._unflip_for_ocr(x_recon, x_start, x_in)
            pred_x0_01 = (x_recon_ocr + 1) / 2
            gt_01 = (x_start_ocr + 1) / 2
            with torch.no_grad():
                gt_feat = self.crnn(gt_01)
            pred_feat = self.crnn(pred_x0_01)
            ocr_loss = F.l1_loss(pred_feat, gt_feat, reduction="sum")
            total = total + lambda_ocr_now * ocr_loss

        if self.single_stage and (self.aux_text or self.aux_soft or self.lambda_ocr > 0 or self.e2_enabled or self.recognition_enabled or lambda_ssim_now > 0 or lambda_sobel_now > 0 or lambda_laplacian_now > 0) or self.predicted_soft_condition or self.reliability_enabled or self.lambda_ocr > 0:
            e2_gate = out.get("e2_gate") if isinstance(out, dict) else None
            e2_adapter_gate = out.get("e2_adapter_gate") if isinstance(out, dict) else None
            e2_adapter_abs = out.get("e2_adapter_abs") if isinstance(out, dict) else None
            e2_residual_l1 = out.get("e2_residual_l1") if isinstance(out, dict) else None
            return {
                "loss": total,
                "diffusion": diff_loss.detach(),
                "aux_text": text_loss.detach() if text_loss is not None else None,
                "aux_soft": soft_loss.detach() if soft_loss is not None else None,
                "e2_aux": e2_aux_loss.detach() if e2_aux_loss is not None else None,
                "e2_edge": e2_edge_loss.detach() if e2_edge_loss is not None else None,
                "e2_gate": e2_gate.detach() if e2_gate is not None else None,
                "e2_adapter_gate": e2_adapter_gate.detach() if e2_adapter_gate is not None else None,
                "e2_adapter_abs": e2_adapter_abs.detach() if e2_adapter_abs is not None else None,
                "e2_residual_l1": e2_residual_l1.detach() if e2_residual_l1 is not None else None,
                "aux_ocr": ocr_loss.detach() if ocr_loss is not None else None,
                "lambda_ocr": x_start.new_tensor(lambda_ocr_now),
                "hf": hf_loss.detach() if hf_loss is not None else None,
                "gap": gap_loss.detach() if gap_loss is not None else None,
                "plain_err": plain_err_loss.detach() if plain_err_loss is not None else None,
                "lambda_hf": x_start.new_tensor(lambda_hf_now),
                "lambda_gap": x_start.new_tensor(lambda_gap_now),
                "ssim": ssim_loss.detach() if ssim_loss is not None else None,
                "sobel": sobel_loss.detach() if sobel_loss is not None else None,
                "laplacian": laplacian_loss.detach() if laplacian_loss is not None else None,
                "lambda_ssim": x_start.new_tensor(lambda_ssim_now),
                "lambda_sobel": x_start.new_tensor(lambda_sobel_now),
                "lambda_laplacian": x_start.new_tensor(lambda_laplacian_now),
                "lambda_e2_aux": x_start.new_tensor(lambda_e2_aux_now),
                "vis": vis_loss.detach() if vis_loss is not None else None,
                "occ": occ_loss.detach() if occ_loss is not None else None,
                "bnd": bnd_loss.detach() if bnd_loss is not None else None,
                **ctc_metrics,
            }

        return total

    def forward(self, x, *args, **kwargs):
        return self.p_losses(x, *args, **kwargs)
