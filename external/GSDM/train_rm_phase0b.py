import argparse
import json
import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
import yaml

import util
from model.model import DDPM, SPM
from phase0b_control_condition import build_corrupted_sobel_control
from phase0b_data import Phase0BRMDataset, expand_structure_for_rm, repo_root, resolve_path


DEFAULT_RATIO_BUCKETS = [0, 10, 20, 30, 40, 50, 60, 70, 80]


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_yaml(args):
    with open(args.config, "r") as f:
        opt = yaml.load(f, Loader=yaml.FullLoader)
    opt["phase"] = args.phase
    if args.gpu_ids is not None:
        opt["gpu_ids"] = [int(x) for x in args.gpu_ids.split(",") if x.strip()]
    gpu_list = ",".join(str(x) for x in opt["gpu_ids"])
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_list
    opt["distributed"] = len(gpu_list.split(",")) > 1
    return opt


def load_spm_checkpoint(path, device):
    ckpt = torch.load(resolve_path(path, repo_root()), map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"], ckpt
    return ckpt, {}


def _ratio_to_percent(value):
    if isinstance(value, str):
        value = value.strip().rstrip("%")
    ratio = float(value)
    if 0.0 < abs(ratio) <= 1.0:
        ratio *= 100.0
    return int(round(ratio))


def _uniform_ratio_probs(ratios):
    p = 1.0 / float(len(ratios))
    return {int(r): p for r in ratios}


def _format_ratio_probs(probs):
    return "{" + ", ".join(f"{int(r)}:{float(probs[int(r)]):.6f}" for r in sorted(probs)) + "}"


def _normalize_ratio_probs(raw_probs, ratios):
    parsed = {}
    for key, value in (raw_probs or {}).items():
        parsed[_ratio_to_percent(key)] = float(value)
    missing = [int(r) for r in ratios if int(r) not in parsed]
    if missing:
        raise ValueError(f"ratio_sampling probabilities missing ratios: {missing}")
    probs = {int(r): max(float(parsed[int(r)]), 0.0) for r in ratios}
    total = sum(probs.values())
    if total <= 0:
        raise ValueError("ratio_sampling probabilities must have positive sum")
    return {r: probs[r] / total for r in probs}


def _extract_ratio_metrics(state):
    if not isinstance(state, dict):
        return None
    metrics = state.get("ratio_metrics") or state.get("metrics")
    if metrics is None:
        ratio_like = {}
        for key, value in state.items():
            try:
                ratio = _ratio_to_percent(key)
            except (TypeError, ValueError):
                continue
            if isinstance(value, dict):
                ratio_like[ratio] = value
        metrics = ratio_like or None
    if not isinstance(metrics, dict):
        return None
    parsed = {}
    for key, value in metrics.items():
        if not isinstance(value, dict):
            continue
        parsed[_ratio_to_percent(key)] = value
    return parsed or None


def _metric_value(metric, names):
    lower = {str(k).lower(): v for k, v in metric.items()}
    for name in names:
        if name.lower() in lower:
            return float(lower[name.lower()])
    return None


def _error_probs_from_metrics(metrics, ratios, eps, gamma, p_min):
    scores = {}
    for ratio in ratios:
        metric = metrics.get(int(ratio))
        if metric is None:
            raise ValueError(f"ratio_sampling metrics missing ratio {ratio}")
        cer = _metric_value(metric, ["CER", "cer"])
        if cer is not None:
            error = cer
        else:
            acc = _metric_value(metric, ["Acc", "acc", "accuracy"])
            if acc is None:
                raise ValueError(f"ratio_sampling metrics for ratio {ratio} need CER or Acc")
            if acc > 1.0:
                acc /= 100.0
            error = 1.0 - acc
        scores[int(ratio)] = float(error + eps) ** float(gamma)
    total = sum(scores.values())
    if total <= 0:
        raise ValueError("ratio_sampling metric scores must have positive sum")
    probs = {r: scores[r] / total for r in scores}
    if p_min > 0:
        probs = {r: max(probs[r], float(p_min)) for r in probs}
        total = sum(probs.values())
        probs = {r: probs[r] / total for r in probs}
    return probs


def _ema_ratio_probs(old_probs, target_probs, momentum):
    mixed = {
        int(r): float(momentum) * float(old_probs[int(r)])
        + (1.0 - float(momentum)) * float(target_probs[int(r)])
        for r in old_probs
    }
    total = sum(mixed.values())
    return {r: mixed[r] / total for r in mixed}


def _load_ratio_state(path):
    path = resolve_path(path, repo_root())
    with open(path, "r") as f:
        if path.suffix.lower() == ".json":
            return json.load(f)
        return yaml.safe_load(f)


def _state_marker(path):
    path = resolve_path(path, repo_root())
    if not path.exists():
        return None
    stat = path.stat()
    return (str(path), stat.st_mtime_ns, stat.st_size)


class OcclusionRatioSampler:
    def __init__(self, dataset, cfg, logger, seed=1234):
        self.cfg = cfg or {}
        self.enabled = bool(self.cfg.get("enabled", False))
        self.mode = str(self.cfg.get("mode", "fixed")).lower()
        self.ratios = [int(r) for r in self.cfg.get("required_ratios", DEFAULT_RATIO_BUCKETS)]
        self.uniform_until_step = int(self.cfg.get("uniform_until_step", 100000))
        self.update_interval = int(self.cfg.get("update_interval", 100000))
        self.state_path = self.cfg.get("state_path")
        self.eps = float(self.cfg.get("eps", 1e-4))
        self.gamma = float(self.cfg.get("gamma", 1.0))
        self.p_min = float(self.cfg.get("p_min", 0.05))
        self.momentum = float(self.cfg.get("momentum", 0.5))
        self.generator = torch.Generator()
        self.generator.manual_seed(int(seed))
        self.last_state_marker = None
        self.last_missing_log_boundary = None

        if not self.enabled:
            self.current_probs = _uniform_ratio_probs(self.ratios)
            return
        if self.mode not in ("fixed", "auto"):
            raise ValueError(f"Unknown ratio_sampling mode: {self.mode}")

        df = getattr(dataset, "df", None)
        if df is None or "target_ratio" not in df.columns:
            raise ValueError("ratio_sampling requires train_set.df['target_ratio']")
        self.sample_ratios = [_ratio_to_percent(v) for v in df["target_ratio"].tolist()]
        self.counts = {r: 0 for r in self.ratios}
        unknown = {}
        for ratio in self.sample_ratios:
            if ratio not in self.counts:
                unknown[ratio] = unknown.get(ratio, 0) + 1
            else:
                self.counts[ratio] += 1
        if unknown:
            raise ValueError(f"ratio_sampling found target_ratio buckets outside config: {unknown}")
        present = {r: c for r, c in self.counts.items() if c > 0}
        if not present:
            raise ValueError("ratio_sampling found no samples in configured ratio buckets")
        missing = [r for r, c in self.counts.items() if c == 0]
        if missing:
            logger.warning(f"ratio_sampling missing buckets in this dataset split/limit: {missing}")
        logger.info(f"ratio_sampling bucket_counts={present}")

        if self.mode == "fixed":
            self.current_probs = _normalize_ratio_probs(
                self.cfg.get("ratio_sampling_probs", self.cfg.get("sampling_probs")),
                self.ratios,
            )
        else:
            self.current_probs = _uniform_ratio_probs(self.ratios)

    def hard_rebalance_active(self, step):
        if not self.enabled:
            return False
        if self.mode == "fixed":
            return True
        return int(step) >= self.uniform_until_step

    def probs_for_step(self, step):
        if self.mode == "auto" and int(step) < self.uniform_until_step:
            return _uniform_ratio_probs(self.ratios)
        return dict(self.current_probs)

    def build_sampler(self, step):
        probs = self.probs_for_step(step)
        present_total = sum(probs[r] for r in self.ratios if self.counts.get(r, 0) > 0)
        if present_total <= 0:
            raise ValueError("ratio_sampling has zero probability on present buckets")
        present_probs = {
            r: probs[r] / present_total
            for r in self.ratios
            if self.counts.get(r, 0) > 0
        }
        weights = [present_probs[ratio] / float(self.counts[ratio]) for ratio in self.sample_ratios]
        return torch.utils.data.WeightedRandomSampler(
            torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(weights),
            replacement=True,
            generator=self.generator,
        )

    def log_current(self, logger, step):
        if not self.enabled:
            return
        logger.info(
            "ratio_sampling "
            f"step={int(step)} "
            f"mode={self.mode} "
            f"hard_rebalance_active={self.hard_rebalance_active(step)} "
            f"sampling_probs={_format_ratio_probs(self.probs_for_step(step))}"
        )

    def maybe_update_from_state(self, logger, step, force=False):
        if not self.enabled or self.mode != "auto" or int(step) < self.uniform_until_step:
            return False
        if not self.state_path:
            return False

        marker = _state_marker(self.state_path)
        boundary = (int(step) // max(self.update_interval, 1)) * max(self.update_interval, 1)
        if marker is None:
            if boundary != self.last_missing_log_boundary and boundary >= self.uniform_until_step:
                logger.info(
                    "ratio_sampling_update "
                    f"step={int(step)} state_path={self.state_path} status=missing_keep_previous "
                    f"sampling_probs={_format_ratio_probs(self.current_probs)}"
                )
                self.last_missing_log_boundary = boundary
            return False
        if marker == self.last_state_marker and not force:
            return False

        state = _load_ratio_state(self.state_path)
        before = dict(self.current_probs)
        source = "metrics"
        metrics = _extract_ratio_metrics(state)
        direct_probs = None
        if isinstance(state, dict):
            direct_probs = (
                state.get("sampling_probs_after")
                or state.get("ratio_sampling_probs_after")
                or state.get("sampling_probs")
                or state.get("ratio_sampling_probs")
            )
        if direct_probs is not None:
            after = _normalize_ratio_probs(direct_probs, self.ratios)
            source = "direct_probs"
        elif metrics is not None:
            target = _error_probs_from_metrics(metrics, self.ratios, self.eps, self.gamma, self.p_min)
            after = _ema_ratio_probs(before, target, self.momentum)
        else:
            raise ValueError(
                "ratio_sampling auto state must contain ratio_metrics/metrics or sampling probabilities"
            )

        self.current_probs = after
        self.last_state_marker = marker

        logger.info(
            "ratio_sampling_update "
            f"step={int(step)} source={source} state_path={self.state_path}"
        )
        if metrics is not None:
            lines = ["ratio_metrics:"]
            for ratio in self.ratios:
                metric = metrics.get(ratio, {})
                acc = _metric_value(metric, ["Acc", "acc", "accuracy"])
                cer = _metric_value(metric, ["CER", "cer"])
                acc_str = "NA" if acc is None else f"{acc:.6f}"
                cer_str = "NA" if cer is None else f"{cer:.6f}"
                lines.append(f"  {ratio}: Acc={acc_str}, CER={cer_str}")
            logger.info("\n".join(lines))
        logger.info(f"sampling_probs_before={_format_ratio_probs(before)}")
        logger.info(f"sampling_probs_after={_format_ratio_probs(after)}")
        return True


def build_spm(opt, device):
    spm_opt = opt["SPM"]
    heads = [h.lower() for h in spm_opt["heads"]]
    if not heads:
        return None, heads, {}
    model = SPM(
        in_channels=3,
        cum=spm_opt["cum"],
        out_channels=len(heads),
    )
    state_dict, meta = load_spm_checkpoint(spm_opt["pretrain"], device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model, heads, meta


def controlnet_opt(opt):
    model_opt = opt.get("model", {})
    unet_opt = model_opt.get("unet", {})
    cfg = unet_opt.get("true_controlnet", {}) or opt.get("true_controlnet", {}) or {}
    if model_opt.get("which_model_G") not in {"sr3_true_controlnet", "verd_semantic_router_v0"}:
        return {}
    return cfg


def _warmup_scale(step, start, steps):
    start = int(start)
    steps = int(steps)
    step = int(step)
    if step <= start:
        return 0.0
    if steps <= 0:
        return 1.0
    return min(1.0, float(step - start + 1) / float(steps))


def build_control_condition(batch, opt, current_step=0):
    cfg = controlnet_opt(opt)
    if not cfg:
        return None
    source = str(cfg.get("control_source", "corrupted")).lower()
    if source in ("corrupted", "image", "rgb"):
        return batch["corrupted"]
    if source in ("corrupted_sobel", "rgb_sobel", "corrupted_edge", "rgb_edge"):
        return build_corrupted_sobel_control(
            batch["corrupted"],
            sobel_norm=float(cfg.get("sobel_norm", 4.0)),
            input_range="minus_one_one",
        )
    if source in ("structure", "predicted_structure", "spm", "corrupted_structure", "rgb_structure"):
        if "structure" not in batch:
            raise ValueError("true_controlnet predicted-structure control requires SPM heads and batch['structure']")
        control = batch["structure"].float()
        if control.shape[1] == 0:
            raise ValueError("true_controlnet predicted-structure control got 0 structure channels; set SPM.heads")
        scale = _warmup_scale(
            current_step,
            cfg.get("structure_warmup_start", cfg.get("semantic_warmup_start", 0)),
            cfg.get("structure_warmup_steps", cfg.get("semantic_warmup_steps", 0)),
        )
        if scale < 1.0:
            control = control * float(scale)
        if str(cfg.get("condition_scale", "native")).lower() in ("zero_one", "0_1"):
            control = ((control + 1.0) * 0.5).clamp(0.0, 1.0)
        if source in ("corrupted_structure", "rgb_structure"):
            rgb = batch["corrupted"].to(device=control.device, dtype=control.dtype)
            control = torch.cat([rgb, control], dim=1)
        return control
    if source in ("aux", "structure", "corrupted_aux", "rgb_aux"):
        keys = [str(k).lower() for k in cfg.get("condition_keys", [])]
        if not keys:
            raise ValueError("true_controlnet aux/structure control_source requires condition_keys")
        maps = []
        for key in keys:
            field = f"aux_{key}"
            if field not in batch:
                raise ValueError(f"true_controlnet condition requires {field}; enable train_dataset.aux_heads")
            maps.append(batch[field].float())
        control = torch.cat(maps, dim=1)
        scale = _warmup_scale(
            current_step,
            cfg.get("aux_warmup_start", cfg.get("semantic_warmup_start", 0)),
            cfg.get("aux_warmup_steps", cfg.get("semantic_warmup_steps", 0)),
        )
        if scale < 1.0:
            control = control * float(scale)
        if str(cfg.get("condition_scale", "zero_one")).lower() in ("minus_one", "-1_1", "neg_one_one"):
            control = control * 2 - 1
        if source in ("corrupted_aux", "rgb_aux"):
            control = torch.cat([batch["corrupted"], control], dim=1)
        return control
    raise ValueError(f"Unknown true_controlnet control_source: {source}")


def main():
    parser = argparse.ArgumentParser(description="train Phase0b GSDM RM")
    parser.add_argument("--config", type=str, default=str(repo_root() / "configs/verd_main.yaml"))
    parser.add_argument("--dataset-root", type=str, help="Canonical manifest directory prepared by the dataset adapter")
    parser.add_argument("--output-root", type=str, help="Separate directory for this training run")
    parser.add_argument("--max-steps", type=int, help="Optional shorter debugging run; default is the paper budget")
    parser.add_argument("--train-limit", type=int, help="Optional small training subset for debugging")
    parser.add_argument("--phase", type=str, choices=["train", "val"], default="train")
    parser.add_argument("--gpu-ids", type=str, default=None,
                        help="CUDA_VISIBLE_DEVICES override, e.g. 0 or 2,3")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    opt = load_yaml(args)
    if not opt.get("gpu_ids") or not torch.cuda.is_available():
        parser.error("The released trainer requires CUDA and at least one visible GPU.")
    if len(opt["gpu_ids"]) != 1:
        parser.error("Use one GPU for the released historical training recipe.")
    if any(v is not None and v <= 0 for v in (args.max_steps, args.train_limit)):
        parser.error("--max-steps and --train-limit must be positive.")
    if args.dataset_root is not None:
        opt["train_dataset"]["root"] = args.dataset_root
    if args.output_root is not None:
        opt["path"]["log"] = args.output_root
    if args.max_steps is not None:
        opt["train"]["n_iter"] = args.max_steps
    if args.train_limit is not None:
        opt["train_dataset"]["limit"] = args.train_limit
    set_seed(args.seed)
    # Keep data order independent of optional module initialization and the
    # diffusion noise RNG, which is essential for mode-by-mode ablations.
    opt["seed"] = int(args.seed)
    if opt["path"].get("resume_state"):
        opt["path"]["resume_state"] = str(resolve_path(opt["path"]["resume_state"], repo_root()))

    logger = logging.getLogger("RM_PHASE0B")
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
    logger.addHandler(handler)

    train_set = Phase0BRMDataset(
        root=opt["train_dataset"]["root"],
        split=opt["train_dataset"]["split"],
        resolution=opt["train_dataset"]["resolution"],
        train=True,
        limit=opt["train_dataset"].get("limit"),
        return_aux_maps=bool(opt["train_dataset"].get("return_aux_maps", False)),
        aux_heads=opt["train_dataset"].get("aux_heads", []),
        augment_flip=bool(opt["train_dataset"].get("augment_flip", False)),
    )
    if not len(train_set):
        raise ValueError("Training manifest is empty after applying the configured filters.")
    ratio_sampling_cfg = opt.get("ratio_sampling", {}) or {}
    ratio_sampler = None
    if bool(ratio_sampling_cfg.get("enabled", False)):
        ratio_sampler = OcclusionRatioSampler(
            train_set,
            ratio_sampling_cfg,
            logger,
            seed=int(opt.get("seed", args.seed)),
        )

    train_loader_generator = torch.Generator()
    train_loader_generator.manual_seed(int(args.seed))

    def build_train_loader(step):
        sampler = ratio_sampler.build_sampler(step) if ratio_sampler is not None else None
        return torch.utils.data.DataLoader(
            train_set,
            batch_size=opt["train_dataset"]["batch_size"],
            shuffle=False if sampler is not None else opt["train_dataset"]["use_shuffle"],
            sampler=sampler,
            num_workers=opt["train_dataset"]["num_workers"],
            pin_memory=True,
            generator=train_loader_generator,
        )

    train_loader = build_train_loader(0)

    log_root = Path(opt["path"]["log"])
    if not log_root.is_absolute():
        log_root = repo_root() / log_root
    if args.output_root is not None and log_root.is_dir() and any(log_root.iterdir()) and not opt["path"].get("resume_state"):
        raise FileExistsError("Use a fresh training output root; refusing to mix runs.")
    logs_path = log_root / opt["train_dataset"]["dataset_name"] / "rm_phase0b_examples"
    ckpt_path = log_root / opt["train_dataset"]["dataset_name"] / "rm_phase0b_checkpoints"
    logs_path.mkdir(parents=True, exist_ok=True)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    logger.info("Initial Dataset Finished")
    logger.info(f"Train samples: {len(train_set)}")

    my_model = DDPM(opt)
    my_model.load_network(logger=logger)
    logger.info("Loading RM_model Finished")
    cache_store = getattr(my_model.netG, "lexicon_cache_store", None)
    experiment_metadata = {
        "seed": int(args.seed),
        "recognition_mode": str((opt.get("recognition", {}) or {}).get("mode", "plain")),
        "lexicon_mapping_mode": getattr(cache_store, "mapping_mode", "none"),
        "lexicon_mapping_seed": getattr(cache_store, "mapping_seed", None),
        "lexicon_mapping_fingerprint": getattr(cache_store, "mapping_fingerprint", None),
        "lexicon_content_mode": str((opt.get("lexicon_condition", {}) or {}).get("content_mode", "none")),
        "lexicon_cache_metadata": getattr(cache_store, "metadata", None),
    }
    (log_root / opt["train_dataset"]["dataset_name"] / "experiment_metadata.json").write_text(
        json.dumps(experiment_metadata, indent=2, default=str)
    )
    logger.info(f"experiment_metadata={experiment_metadata}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spm, heads, spm_meta = build_spm(opt, device)
    repeat = int(opt["SPM"].get("condition_repeat", 1))
    logger.info(f"Loading pretrain SPM_model Finished; heads={heads}, repeat={repeat}")
    if spm_meta.get("heads") and [h.lower() for h in spm_meta["heads"]] != heads:
        logger.warning(f"SPM checkpoint heads {spm_meta['heads']} differ from config heads {heads}")

    current_step = getattr(my_model, "begin_step", 0)
    current_epoch = getattr(my_model, "begin_epoch", 0)
    n_iter = opt["train"]["n_iter"]
    if ratio_sampler is not None:
        ratio_sampler.maybe_update_from_state(logger, current_step, force=True)
        ratio_sampler.log_current(logger, current_step)
        train_loader = build_train_loader(current_step)

    while current_step < n_iter:
        rebuild_loader = False
        for train_data in tqdm(train_loader, desc=f"epoch:{current_epoch}, starting_step:{current_step}"):
            current_step += 1
            if current_step > n_iter:
                break

            img_corrupted = train_data["corrupted"]
            if spm is None:
                pred_heads = img_corrupted.new_empty(
                    img_corrupted.shape[0], 0, img_corrupted.shape[2], img_corrupted.shape[3]
                )
            else:
                with torch.no_grad():
                    pred_heads = spm(((img_corrupted + 1) / 2).to(device))
                    pred_heads = expand_structure_for_rm(pred_heads, repeat=repeat)
            train_data["structure"] = pred_heads
            control_condition = build_control_condition(train_data, opt, current_step=current_step)
            if control_condition is not None:
                train_data["control_condition"] = control_condition

            # Preserve only the transcript metadata required by the optional CTC
            # auxiliary loss. Plain mode continues to receive tensor-only data.
            model_data = {k: v for k, v in train_data.items() if torch.is_tensor(v)}
            if bool((opt.get("recognition", {}) or {}).get("enabled", False)):
                model_data["text"] = train_data["text"]
            my_model.current_step = current_step
            my_model.feed_data(model_data)
            my_model.optimize_parameters()

            if current_step % opt["train"]["print_freq"] == 0:
                logs = my_model.get_current_log()
                message = "<epoch:{:3d}, iter:{:8,d}> ".format(current_epoch, current_step)
                for k, v in logs.items():
                    message += "{:s}: {:.4e} ".format(k, v)
                logger.info(message)
                if ratio_sampler is not None:
                    if ratio_sampler.maybe_update_from_state(logger, current_step):
                        rebuild_loader = True
                    ratio_sampler.log_current(logger, current_step)

            if current_step % opt["train"]["save_checkpoint_freq"] == 0 or current_step == n_iter:
                logger.info("Saving models and training states.")
                my_model.save_network(save_dir=str(ckpt_path), epoch=current_epoch, iter_step=current_step)
                logger.info(f"checkpoint step={current_step} path={ckpt_path}")

            if current_step % opt["train"]["val_freq"] == 0:
                logger.info("Generating fixed training-subset preview images...")
                my_model.set_new_noise_schedule(opt["model"]["beta_schedule"]["val"], schedule_phase="val")
                loader = util._loader_subset(train_loader, opt["train"]["n_validation_images"], randomize=False)
                list_save_img = []
                for val_batch in loader:
                    img_corrupted = val_batch["corrupted"]
                    if spm is None:
                        pred_heads = img_corrupted.new_empty(
                            img_corrupted.shape[0], 0, img_corrupted.shape[2], img_corrupted.shape[3]
                        )
                    else:
                        with torch.no_grad():
                            pred_heads = spm(((img_corrupted + 1) / 2).to(device))
                            pred_heads = expand_structure_for_rm(pred_heads, repeat=repeat).cpu()
                    val_batch["structure"] = pred_heads
                    control_condition = build_control_condition(val_batch, opt, current_step=current_step)
                    img_gt = val_batch["gt"].squeeze()
                    input_data = torch.cat((img_corrupted, pred_heads), dim=1)
                    sample_input = img_corrupted if bool(opt.get("single_stage", {}).get("enabled", False)) else input_data
                    with torch.no_grad():
                        if control_condition is None:
                            if getattr(my_model.netG, "lexicon_cache_store", None) is not None:
                                my_model.feed_data({"input": sample_input, "sample_index": val_batch["sample_index"]})
                            else:
                                my_model.feed_data(sample_input)
                        else:
                            my_model.feed_data({
                                "input": sample_input,
                                "control_condition": control_condition,
                            })
                        prediction = my_model.test()
                        # Ensure exactly 3 channels for RGB preview visualization
                        if pred_heads.shape[1] == 0:
                            preview_structure = torch.zeros_like(img_corrupted)
                        elif pred_heads.shape[1] >= 3:
                            preview_structure = pred_heads[:, :3]
                        else:
                            n = (3 + pred_heads.shape[1] - 1) // pred_heads.shape[1]  # ceil(3 / heads)
                            preview_structure = pred_heads.repeat(1, n, 1, 1)[:, :3, :, :]
                        list_save_img.append(torch.cat(
                            (img_corrupted.squeeze(), preview_structure.squeeze(), prediction.cpu().squeeze(), img_gt),
                            dim=2,
                        ))
                final_img = torch.cat(list_save_img, dim=1)
                final_img = util.tensor2img(final_img)
                util.save_img(final_img, str(logs_path / f"step_{str(current_step).zfill(6)}.png"))
                my_model.set_new_noise_schedule(opt["model"]["beta_schedule"]["train"], schedule_phase="train")
                # my_model.test() switches netG to eval mode. Restore training mode
                # before the next optimization step (required by cuDNN RNN backward,
                # and also correct for dropout/norm behavior in every architecture).
                my_model.netG.train()
                logger.info(f"step_{current_step}.png generated successfully")

            if rebuild_loader:
                train_loader = build_train_loader(current_step)
                break

        if rebuild_loader:
            continue
        current_epoch += 1


if __name__ == "__main__":
    main()
