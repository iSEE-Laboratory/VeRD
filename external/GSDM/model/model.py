import logging
from collections import OrderedDict
import torch
import torch.nn as nn
import os
import model.networks as networks
from .base_model import BaseModel
from .networks import Conv_bn_block, Res_block
logger = logging.getLogger("base")

# define structure prediction module
class SPM(torch.nn.Module):
    def __init__(self, in_channels, cum, get_feature_map=False, out_channels=1):
        super().__init__()
        self.cnum = cum
        self.get_feature_map = get_feature_map
        self.out_channels = out_channels
        self.res_block = Res_block(in_channels, self.cnum)
        self._conv1_1 = Conv_bn_block(in_channels=in_channels, out_channels=self.cnum, kernel_size=3, stride=1, padding=2, dilation=2)
        self._conv1_2 = Conv_bn_block(in_channels=self.cnum, out_channels=self.cnum, kernel_size=3, stride=1, padding=2, dilation=2)
        self._pool1 = torch.nn.Conv2d(in_channels=self.cnum, out_channels=2 * self.cnum, kernel_size=3, stride=2, padding=1)
        self._conv2_1 = Conv_bn_block(in_channels=2 * self.cnum, out_channels=2 * self.cnum, kernel_size=3, stride=1, padding=2, dilation=2)
        self._conv2_2 = Conv_bn_block(in_channels=2 * self.cnum, out_channels=2 * self.cnum, kernel_size=3, stride=1, padding=2, dilation=2)
        self._pool2 = torch.nn.Conv2d(in_channels=2 * self.cnum, out_channels=4 * self.cnum, kernel_size=3, stride=2, padding=1)
        self._conv3_1 = Conv_bn_block(in_channels=4 * self.cnum, out_channels=4 * self.cnum, kernel_size=3, stride=1, padding=2, dilation=2)
        self._conv3_2 = Conv_bn_block(in_channels=4 * self.cnum, out_channels=4 * self.cnum, kernel_size=3, stride=1, padding=2, dilation=2)
        self._pool3 = torch.nn.Conv2d(in_channels=4 * self.cnum, out_channels=8 * self.cnum, kernel_size=3, stride=2, padding=1)
        self._conv4_1 = Conv_bn_block(in_channels=8 * self.cnum, out_channels=8 * self.cnum, kernel_size=3, stride=1, padding=2, dilation=2)
        self._conv4_2 = Conv_bn_block(in_channels=8 * self.cnum, out_channels=8 * self.cnum, kernel_size=3, stride=1, padding=2, dilation=2)
        self._deconv1 = torch.nn.ConvTranspose2d(8 * self.cnum, 4 * self.cnum, kernel_size=2, stride=2)
        self._bn1 = torch.nn.BatchNorm2d(4 * self.cnum)
        self._conv5_1 = Conv_bn_block(in_channels=4 * self.cnum, out_channels=4 * self.cnum, kernel_size=3, stride=1, padding=2, dilation=2)
        self._conv5_2 = Conv_bn_block(in_channels=4 * self.cnum, out_channels=4 * self.cnum, kernel_size=3, stride=1, padding=2, dilation=2)
        self._deconv2 = torch.nn.ConvTranspose2d(4 * self.cnum, 2 * self.cnum, kernel_size=2, stride=2)
        self._bn2 = torch.nn.BatchNorm2d(2 * self.cnum)
        self._conv6_1 = Conv_bn_block(in_channels=2 * self.cnum, out_channels=2 * self.cnum, kernel_size=3, stride=1, padding=2, dilation=2)
        self._conv6_2 = Conv_bn_block(in_channels=2 * self.cnum, out_channels=2 * self.cnum, kernel_size=3, stride=1, padding=2, dilation=2)
        self._deconv3 = torch.nn.ConvTranspose2d(2 * self.cnum, self.cnum, kernel_size=2, stride=2)
        self._bn3 = torch.nn.BatchNorm2d(self.cnum)
        self._conv7 = torch.nn.Conv2d(in_channels=self.cnum, out_channels=out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = self.res_block(x)
        x = self._conv1_1(x)
        x = self._conv1_2(x)
        f1 = x
        x = torch.nn.functional.elu(self._pool1(x), alpha=1.0)
        x = self._conv2_1(x)
        x = self._conv2_2(x)
        f2 = x
        x = torch.nn.functional.elu(self._pool2(x), alpha=1.0)
        x = self._conv3_1(x)
        x = self._conv3_2(x)
        f3 = x
        x = torch.nn.functional.elu(self._pool3(x), alpha=1.0)
        x = self._conv4_1(x)
        x = self._conv4_2(x)
        f4 = x
        x = self._deconv1(x)
        x = torch.add(x, f3)
        x = torch.nn.functional.elu(self._bn1(x), alpha=1.0)
        x = self._conv5_1(x)
        x = self._conv5_2(x)
        x = self._deconv2(x)
        x = torch.add(x, f2)
        x = torch.nn.functional.elu(self._bn2(x), alpha=1.0)
        x = self._conv6_1(x)
        x = self._conv6_2(x)
        x = self._deconv3(x)
        x = torch.add(x, f1)
        x = torch.nn.functional.elu(self._bn3(x), alpha=1.0)
        x = torch.tanh(self._conv7(x))
        if self.get_feature_map:
            return x, [f1, f2, f3, f4]
        else:
            return x

    def load_network(self, opt):
        if opt["SPM"]["resume_state"] is not None:
            state_dict = torch.load(opt["SPM"]["resume_state"])
            self.load_state_dict(state_dict, strict=False)


class DDPM(BaseModel):
    def __init__(self, opt):
        super(DDPM, self).__init__(opt)
        self.netG = self.set_device(networks.define_G(opt))
        self.schedule_phase = None
        self.set_T(opt["model"]["diffusion"]["sampling_timesteps"])
        self.set_loss()
        self.set_new_noise_schedule(opt["model"]["beta_schedule"]["train"], schedule_phase="train")
        if self.opt["phase"] == "train":
            self.netG.train()
            if opt["model"]["finetune_norm"]:
                optim_params = []
                for k, v in self.netG.named_parameters():
                    v.requires_grad = False
                    if k.find("transformer") >= 0:
                        v.requires_grad = True
                        v.data.zero_()
                        optim_params.append(v)
                        logger.info("Params [{:s}] initialized to 0 and will optimize.".format(k))
            else:
                optim_params = list(self.netG.parameters())

            self.optG = torch.optim.Adam(optim_params, lr=opt["train"]["optimizer"]["lr"])
            self.log_dict = OrderedDict()
        self.print_network()

    def feed_data(self, data):
        self.data = self.set_device(data)

    def optimize_parameters(self):
        self.optG.zero_grad()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        if hasattr(self.netG, "module"):
            net_for_step = self.netG.module
        else:
            net_for_step = self.netG
        if hasattr(net_for_step, "set_current_step"):
            net_for_step.set_current_step(getattr(self, "current_step", 0))
        loss_out = self.netG(self.data)

        b, c, h, w = self.data["gt"].shape
        norm = int(b * c * h * w)

        if isinstance(loss_out, dict):
            loss_sum = loss_out["loss"]
            l_total = loss_sum.sum() / norm
            l_total.backward()
            self.log_dict["l_pix"] = l_total.item()
            self.log_dict["l_total"] = l_total.item()
            if loss_out.get("diffusion") is not None:
                self.log_dict["l_diffusion"] = loss_out["diffusion"].sum().item() / norm
            if loss_out.get("aux_text") is not None:
                self.log_dict["l_aux_text"] = loss_out["aux_text"].sum().item() / norm
            if loss_out.get("aux_soft") is not None:
                self.log_dict["l_aux_soft"] = loss_out["aux_soft"].sum().item() / norm
            if loss_out.get("e2_aux") is not None:
                self.log_dict["l_e2_aux"] = loss_out["e2_aux"].sum().item() / norm
            if loss_out.get("e2_edge") is not None:
                self.log_dict["l_e2_edge_final"] = loss_out["e2_edge"].sum().item() / norm
            if loss_out.get("e2_gate") is not None:
                self.log_dict["e2_gate"] = loss_out["e2_gate"].mean().item()
            if loss_out.get("e2_adapter_gate") is not None:
                self.log_dict["e2_adapter_gate"] = loss_out["e2_adapter_gate"].mean().item()
            if loss_out.get("e2_adapter_abs") is not None:
                self.log_dict["e2_adapter_abs"] = loss_out["e2_adapter_abs"].mean().item()
            if loss_out.get("e2_residual_l1") is not None:
                self.log_dict["e2_residual_l1"] = loss_out["e2_residual_l1"].mean().item()
            if loss_out.get("aux_ocr") is not None:
                self.log_dict["l_aux_ocr"] = loss_out["aux_ocr"].sum().item() / norm
            if loss_out.get("lambda_ocr") is not None:
                self.log_dict["lambda_ocr"] = loss_out["lambda_ocr"].mean().item()
            if loss_out.get("hf") is not None:
                self.log_dict["l_hf"] = loss_out["hf"].sum().item() / norm
            if loss_out.get("gap") is not None:
                self.log_dict["l_gap"] = loss_out["gap"].sum().item() / norm
            if loss_out.get("plain_err") is not None:
                self.log_dict["l_plain_err"] = loss_out["plain_err"].sum().item() / norm
            if loss_out.get("lambda_hf") is not None:
                self.log_dict["lambda_hf"] = loss_out["lambda_hf"].mean().item()
            if loss_out.get("lambda_gap") is not None:
                self.log_dict["lambda_gap"] = loss_out["lambda_gap"].mean().item()
            if loss_out.get("ssim") is not None:
                self.log_dict["l_ssim"] = loss_out["ssim"].sum().item() / norm
            if loss_out.get("sobel") is not None:
                self.log_dict["l_sobel"] = loss_out["sobel"].sum().item() / norm
            if loss_out.get("laplacian") is not None:
                self.log_dict["l_laplacian"] = loss_out["laplacian"].sum().item() / norm
            if loss_out.get("lambda_ssim") is not None:
                self.log_dict["lambda_ssim"] = loss_out["lambda_ssim"].mean().item()
            if loss_out.get("lambda_sobel") is not None:
                self.log_dict["lambda_sobel"] = loss_out["lambda_sobel"].mean().item()
            if loss_out.get("lambda_laplacian") is not None:
                self.log_dict["lambda_laplacian"] = loss_out["lambda_laplacian"].mean().item()
            if loss_out.get("lambda_e2_aux") is not None:
                self.log_dict["lambda_e2_aux"] = loss_out["lambda_e2_aux"].mean().item()
            if loss_out.get("vis") is not None:
                self.log_dict["l_vis"] = loss_out["vis"].sum().item() / norm
            if loss_out.get("occ") is not None:
                self.log_dict["l_occ"] = loss_out["occ"].sum().item() / norm
            if loss_out.get("bnd") is not None:
                self.log_dict["l_bnd"] = loss_out["bnd"].sum().item() / norm
            if loss_out.get("ctc_loss") is not None:
                self.log_dict["l_ctc"] = loss_out["ctc_loss"].item()
            for key in (
                "lambda_ctc", "ctc_greedy_cer", "ctc_greedy_acc", "ctc_entropy_mean",
                "ctc_blank_prob_mean", "ctc_target_length_mean", "ctc_input_length_mean",
                "ctc_feature_channels", "ctc_feature_height", "ctc_feature_width",
                "bottleneck_condition_gate", "decoder_s2_condition_gate",
                "bottleneck_attention_delta_norm", "decoder_s2_attention_delta_norm",
                "bottleneck_effective_residual_norm", "decoder_s2_effective_residual_norm",
                "bottleneck_effective_residual_ratio", "decoder_s2_effective_residual_ratio",
                "ctc_max_posterior_mean",
                "bottleneck_spatial_gate", "decoder_s2_spatial_gate", "sequence_condition_norm",
                "bottleneck_spatial_condition_mean", "bottleneck_spatial_condition_std", "bottleneck_spatial_condition_max",
                "decoder_s2_spatial_condition_mean", "decoder_s2_spatial_condition_std", "decoder_s2_spatial_condition_max",
                "bottleneck_spatial_delta_norm", "decoder_s2_spatial_delta_norm",
                "bottleneck_spatial_effective_residual_norm", "decoder_s2_spatial_effective_residual_norm",
                "bottleneck_spatial_effective_residual_ratio", "decoder_s2_spatial_effective_residual_ratio",
                "lexicon_reliability_mean", "lexicon_available_ratio", "lexicon_dropout_ratio",
                "fallback_used_ratio", "lexicon_confidence_mean", "lexicon_sequence_condition_norm",
                "lexicon_sequence_condition_mean", "lexicon_sequence_condition_std",
                "bottleneck_lexicon_condition_norm", "bottleneck_lexicon_gate", "bottleneck_lexicon_delta_norm",
                "bottleneck_lexicon_effective_residual_norm", "bottleneck_lexicon_effective_residual_ratio",
                "decoder_s2_lexicon_gate", "decoder_s2_lexicon_delta_norm",
                "decoder_s2_lexicon_effective_residual_norm", "decoder_s2_lexicon_effective_residual_ratio",
                "context_modulation_mean", "context_modulation_std", "context_modulation_abs_max",
            ):
                if loss_out.get(key) is not None:
                    self.log_dict[key] = loss_out[key].mean().item()
            denoise_fn = getattr(net_for_step, "denoise_fn", None)
            ctc_head = getattr(denoise_fn, "ctc_head", None) if denoise_fn is not None else None
            if ctc_head is not None:
                grad_sq = [param.grad.detach().float().pow(2).sum() for param in ctc_head.parameters() if param.grad is not None]
                if grad_sq:
                    self.log_dict["ctc_head_grad_norm"] = torch.stack(grad_sq).sum().sqrt().item()
                gru = getattr(ctc_head, "gru", None)
                if gru is not None:
                    gru_grads = [p.grad.detach().float().pow(2).sum() for p in gru.parameters() if p.grad is not None]
                    if gru_grads:
                        self.log_dict["bigru_grad_norm"] = torch.stack(gru_grads).sum().sqrt().item()
                # This records whether the diffusion branch is configured to
                # reach the recognizer; isolated unit tests verify the actual path.
                self.log_dict["diffusion_to_bigru_enabled"] = float(
                    not bool(getattr(denoise_fn, "detach_condition", True))
                    and (getattr(denoise_fn, "text_conditioner", None) is not None
                         or getattr(denoise_fn, "spatial_conditioner", None) is not None
                         or getattr(denoise_fn, "context_modulation_projection", None) is not None)
                )
            conditioner = getattr(denoise_fn, "text_conditioner", None) if denoise_fn is not None else None
            if conditioner is None and denoise_fn is not None:
                conditioner = getattr(denoise_fn, "spatial_conditioner", None)
            for name, module in (
                ("char_embedding_grad_norm", getattr(conditioner, "char_embedding", None)),
                ("condition_projection_grad_norm", getattr(conditioner, "projection", None)),
                ("bottleneck_cross_attention_grad_norm", getattr(denoise_fn, "bottleneck_text_attention", None)),
                ("decoder_s2_cross_attention_grad_norm", getattr(denoise_fn, "decoder_s2_text_attention", None)),
                ("bottleneck_spatial_projection_grad_norm", getattr(denoise_fn, "bottleneck_spatial_injection", None)),
                ("decoder_s2_spatial_projection_grad_norm", getattr(denoise_fn, "decoder_s2_spatial_injection", None)),
                ("lexicon_char_embedding_grad_norm", getattr(getattr(denoise_fn, "lexicon_conditioner", None), "char_embedding", None)),
                ("lexicon_condition_projection_grad_norm", getattr(getattr(denoise_fn, "lexicon_conditioner", None), "projection", None)),
                ("bottleneck_lexicon_projection_grad_norm", getattr(denoise_fn, "bottleneck_lexicon_injection", None)),
                ("decoder_s2_lexicon_projection_grad_norm", getattr(denoise_fn, "decoder_s2_lexicon_injection", None)),
                ("context_modulation_projection_grad_norm", getattr(denoise_fn, "context_modulation_projection", None)),
            ):
                if module is not None:
                    grads = [p.grad.detach().float().pow(2).sum() for p in module.parameters() if p.grad is not None]
                    if grads:
                        self.log_dict[name] = torch.stack(grads).sum().sqrt().item()
            if denoise_fn is not None:
                backbone_grads = [
                    p.grad.detach().float().pow(2).sum()
                    for name, p in denoise_fn.named_parameters()
                    if p.grad is not None and not name.startswith((
                        "ctc_head.", "text_conditioner.", "bottleneck_text_attention.", "decoder_s2_text_attention.",
                        "spatial_conditioner.", "bottleneck_spatial_injection.", "decoder_s2_spatial_injection.",
                        "lexicon_conditioner.", "bottleneck_lexicon_injection.", "decoder_s2_lexicon_injection."
                        , "context_modulation_projection."
                    ))
                ]
                if backbone_grads:
                    self.log_dict["diffusion_backbone_grad_norm"] = torch.stack(backbone_grads).sum().sqrt().item()
            if torch.cuda.is_available():
                scale = float(1024 ** 2)
                self.log_dict["cuda_peak_allocated_mb"] = torch.cuda.max_memory_allocated() / scale
                self.log_dict["cuda_peak_reserved_mb"] = torch.cuda.max_memory_reserved() / scale
        else:
            l_pix = loss_out.sum() / norm
            l_pix.backward()
            self.log_dict["l_pix"] = l_pix.item()
            denoise_fn = getattr(net_for_step, "denoise_fn", None)
            if denoise_fn is not None:
                grads = [p.grad.detach().float().pow(2).sum() for p in denoise_fn.parameters() if p.grad is not None]
                if grads:
                    self.log_dict["diffusion_backbone_grad_norm"] = torch.stack(grads).sum().sqrt().item()
            if torch.cuda.is_available():
                scale = float(1024 ** 2)
                self.log_dict["cuda_peak_allocated_mb"] = torch.cuda.max_memory_allocated() / scale
                self.log_dict["cuda_peak_reserved_mb"] = torch.cuda.max_memory_reserved() / scale

        self.optG.step()
        denoise_fn = getattr(net_for_step, "denoise_fn", None)
        if denoise_fn is not None and hasattr(denoise_fn, "get_control_gate_metrics"):
            for key, value in denoise_fn.get_control_gate_metrics().items():
                if isinstance(value, (int, float)):
                    self.log_dict[key] = float(value)

    def set_T(self, step):
        self.netG.sampling_timesteps = step

    sample_method = "DDIM"

    def test(self, continous=False):
        self.netG.eval()
        if isinstance(self.netG, nn.DataParallel):
            self.Output = self.Reconstruction_Parallel()
        else:
            self.Output = self.Reconstruction()
        return self.Output

    def sample(self, batch_size=1, continous=False):
        self.netG.eval()
        with torch.no_grad():
            if isinstance(self.netG, nn.DataParallel):
                self.Output = self.netG.module.sample(batch_size, continous)
            else:
                self.Output = self.netG.sample(batch_size, continous)
        self.netG.train()
        return self.Output

    def Reconstruction(self):
        return self.netG.super_resolution(self.data, sample_method=getattr(self, "sample_method", "DDIM"))

    def Reconstruction_Parallel(self):
        return self.netG.module.super_resolution(self.data, sample_method=getattr(self, "sample_method", "DDIM"))

    def set_loss(self):
        if isinstance(self.netG, nn.DataParallel):
            self.netG.module.set_loss(self.device)
        else:
            self.netG.set_loss(self.device)

    def set_new_noise_schedule(self, schedule_opt, schedule_phase="train"):
        if self.schedule_phase is None or self.schedule_phase != schedule_phase:
            self.schedule_phase = schedule_phase
            if isinstance(self.netG, nn.DataParallel):
                self.netG.module.set_new_noise_schedule(schedule_opt, self.device)
            else:
                self.netG.set_new_noise_schedule(schedule_opt, self.device)

    def get_current_log(self):
        return self.log_dict

    def print_network(self):
        s, n = self.get_network_description(self.netG)
        if isinstance(self.netG, nn.DataParallel):
            net_struc_str = "{} - {}".format(self.netG.__class__.__name__, self.netG.module.__class__.__name__)
        else:
            net_struc_str = "{}".format(self.netG.__class__.__name__)
        logger.info("Network G structure: {}, with parameters: {:,d}".format(net_struc_str, n))
        logger.info(s)

    def save_network(self, save_dir, epoch, iter_step):
        gen_path = os.path.join(save_dir, "I{}_E{}_gen.pth".format(iter_step, epoch))
        opt_path = os.path.join(save_dir, "I{}_E{}_opt.pth".format(iter_step, epoch))
        network = self.netG
        if isinstance(self.netG, nn.DataParallel):
            network = network.module
        state_dict = network.state_dict()
        state_dict = OrderedDict((k, v) for k, v in state_dict.items() if not k.startswith("crnn."))
        for key, param in state_dict.items():
            state_dict[key] = param.cpu()
        torch.save(state_dict, gen_path)
        opt_state = {"epoch": epoch, "iter": iter_step, "scheduler": None, "optimizer": None}
        opt_state["optimizer"] = self.optG.state_dict()
        torch.save(opt_state, opt_path)
        logger.info("Saved model in [{:s}] ...".format(gen_path))

    def load_network(self, logger):
        load_path = self.opt["path"]["resume_state"]
        if load_path is not None:
            logger.info("Loading pretrained model for G [{:s}] ...".format(load_path))
            gen_path = "{}_gen.pth".format(load_path)
            network = self.netG
            if isinstance(self.netG, nn.DataParallel):
                network = network.module
            strict_resume = not (
                self.opt["model"].get("finetune_norm")
                or self.opt["path"].get("strict_resume") is False
                or self.opt["path"].get("resume_network_only")
            )
            state_dict = torch.load(gen_path)
            denoise_fn = getattr(network, "denoise_fn", None)
            allowed_new_prefixes = []
            if getattr(denoise_fn, "ctc_head", None) is not None:
                allowed_new_prefixes.append("denoise_fn.ctc_head.")
            if getattr(denoise_fn, "text_conditioner", None) is not None:
                allowed_new_prefixes.extend([
                    "denoise_fn.text_conditioner.",
                    "denoise_fn.bottleneck_text_attention.",
                    "denoise_fn.decoder_s2_text_attention.",
                ])
            if getattr(denoise_fn, "spatial_conditioner", None) is not None:
                allowed_new_prefixes.extend([
                    "denoise_fn.spatial_conditioner.",
                    "denoise_fn.bottleneck_spatial_injection.",
                    "denoise_fn.decoder_s2_spatial_injection.",
                ])
            if getattr(denoise_fn, "lexicon_conditioner", None) is not None:
                allowed_new_prefixes.extend([
                    "denoise_fn.lexicon_conditioner.",
                    "denoise_fn.bottleneck_lexicon_injection.",
                    "denoise_fn.decoder_s2_lexicon_injection.",
                ])
            compatibility_new_modules = bool(allowed_new_prefixes) and any(
                not any(key.startswith(prefix) for key in state_dict)
                for prefix in allowed_new_prefixes
            )
            if compatibility_new_modules:
                # Keep all pre-existing tensors strict; only explicitly opt-in
                # recognition/conditioning modules may be newly initialized.
                missing, unexpected = network.load_state_dict(state_dict, strict=False)
                disallowed_missing = [key for key in missing if not any(key.startswith(prefix) for prefix in allowed_new_prefixes)]
                allowed_obsolete_prefixes = []
                if getattr(denoise_fn, "spatial_conditioner", None) is not None:
                    # Spatial conditioning intentionally replaces the previous
                    # sequence cross-attention modules.
                    allowed_obsolete_prefixes = [
                        "denoise_fn.text_conditioner.",
                        "denoise_fn.bottleneck_text_attention.",
                        "denoise_fn.decoder_s2_text_attention.",
                    ]
                disallowed_unexpected = [key for key in unexpected if not any(key.startswith(prefix) for prefix in allowed_obsolete_prefixes)]
                if disallowed_missing or disallowed_unexpected:
                    raise RuntimeError(
                        "Checkpoint compatibility rejected: "
                        f"missing(non-CTC)={disallowed_missing[:8]}, unexpected={disallowed_unexpected[:8]}"
                    )
                logger.info(
                    "Loaded checkpoint with newly initialized recognition/condition modules; "
                    f"missing keys ({len(missing)}): " + ", ".join(missing[:8])
                )
            else:
                missing, unexpected = network.load_state_dict(state_dict, strict=strict_resume)
            if not strict_resume and not compatibility_new_modules:
                logger.info("Partial network resume: missing={}, unexpected={}".format(len(missing), len(unexpected)))
                if missing:
                    logger.info("  missing keys sample: " + ", ".join(missing[:8]))
                if unexpected:
                    logger.info("  unexpected keys sample: " + ", ".join(unexpected[:8]))
            if self.opt["phase"] == "train" and not self.opt["path"].get("resume_network_only"):
                if compatibility_new_modules:
                    logger.info("Skipping optimizer state because newly initialized parameter groups were added.")
                    return
                opt_path = "{}_opt.pth".format(load_path)
                opt = torch.load(opt_path)
                self.optG.load_state_dict(opt["optimizer"])
                self.begin_step = opt["iter"]
                self.begin_epoch = opt["epoch"]


class GSDM(torch.nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.device = torch.device("cuda" if opt["gpu_ids"] is not None else "cpu")
        self.SPM = SPM(
            in_channels=opt["SPM"]["in_channels"],
            cum=opt["SPM"]["cum"],
            get_feature_map=opt["SPM"]["feature_map"]
        ).to(self.device)
        opt["RM"]["gpu_ids"] = opt["gpu_ids"]
        opt["RM"]["distributed"] = opt["distributed"]
        self.RM = DDPM(opt["RM"])
        if opt["phase"] == "val":
            self.RM.set_new_noise_schedule(opt["RM"]["model"]["beta_schedule"]["val"], schedule_phase="val")

    def prepare_data(self, input, sp):
        ret_x = input * 2 - 1
        return torch.cat((ret_x, sp, sp, sp), dim=1)

    def feed_data(self, my_data):
        return my_data.to(self.device)

    def inference(self, x):
        x = self.feed_data(x)
        with torch.no_grad():
            self.SPM.eval()
            sp = self.SPM(x)
            rm_input = self.prepare_data(input=x, sp=sp)
            self.RM.feed_data(rm_input)
            return {"SPM": sp, "RM": self.RM.test()}

    def load_network(self, logger):
        self.SPM.load_network(self.opt)
        self.RM.load_network(logger=logger)
