import math
import torch
from torch import nn
from torch.nn import functional as F
from inspect import isfunction


def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


def zero_module(module):
    for p in module.parameters():
        p.detach().zero_()
    return module


class PositionalEncoding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, noise_level):
        count = self.dim // 2
        step = torch.arange(count, dtype=noise_level.dtype, device=noise_level.device) / count
        encoding = noise_level.unsqueeze(1) * torch.exp(-math.log(1e4) * step.unsqueeze(0))
        return torch.cat([torch.sin(encoding), torch.cos(encoding)], dim=-1)


class FeatureWiseAffine(nn.Module):
    def __init__(self, in_channels, out_channels, use_affine_level=False):
        super().__init__()
        self.use_affine_level = use_affine_level
        self.noise_func = nn.Sequential(nn.Linear(in_channels, out_channels * (1 + self.use_affine_level)))

    def forward(self, x, noise_embed):
        batch = x.shape[0]
        if self.use_affine_level:
            gamma, beta = self.noise_func(noise_embed).view(batch, -1, 1, 1).chunk(2, dim=1)
            return (1 + gamma) * x + beta
        return x + self.noise_func(noise_embed).view(batch, -1, 1, 1)


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class Upsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):
        return self.conv(self.up(x))


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=32, dropout=0):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(groups, dim),
            Swish(),
            nn.Dropout(dropout) if dropout != 0 else nn.Identity(),
            nn.Conv2d(dim, dim_out, 3, padding=1),
        )

    def forward(self, x):
        return self.block(x)


class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, noise_level_emb_dim=None, dropout=0, use_affine_level=False, norm_groups=32):
        super().__init__()
        self.noise_func = FeatureWiseAffine(noise_level_emb_dim, dim_out, use_affine_level)
        self.block1 = Block(dim, dim_out, groups=norm_groups)
        self.block2 = Block(dim_out, dim_out, groups=norm_groups, dropout=dropout)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb):
        h = self.block1(x)
        h = self.noise_func(h, time_emb)
        h = self.block2(h)
        return h + self.res_conv(x)


class SelfAttention(nn.Module):
    def __init__(self, in_channel, n_head=1, norm_groups=32):
        super().__init__()
        self.n_head = n_head
        self.norm = nn.GroupNorm(norm_groups, in_channel)
        self.qkv = nn.Conv2d(in_channel, in_channel * 3, 1, bias=False)
        self.out = nn.Conv2d(in_channel, in_channel, 1)

    def forward(self, input):
        batch, channel, height, width = input.shape
        n_head = self.n_head
        head_dim = channel // n_head
        norm = self.norm(input)
        qkv = self.qkv(norm).view(batch, n_head, head_dim * 3, height, width)
        query, key, value = qkv.chunk(3, dim=2)
        attn = torch.einsum("bnchw, bncyx -> bnhwyx", query, key).contiguous() / math.sqrt(channel)
        attn = attn.view(batch, n_head, height, width, -1)
        attn = torch.softmax(attn, -1)
        attn = attn.view(batch, n_head, height, width, height, width)
        out = torch.einsum("bnhwyx, bncyx -> bnchw", attn, value).contiguous()
        out = self.out(out.view(batch, channel, height, width))
        return out + input


class ResnetBlocWithAttn(nn.Module):
    def __init__(self, dim, dim_out, *, noise_level_emb_dim=None, norm_groups=32, dropout=0, with_attn=False):
        super().__init__()
        self.with_attn = with_attn
        self.res_block = ResnetBlock(
            dim, dim_out, noise_level_emb_dim, norm_groups=norm_groups, dropout=dropout
        )
        if with_attn:
            self.attn = SelfAttention(dim_out, norm_groups=norm_groups)

    def forward(self, x, time_emb):
        x = self.res_block(x, time_emb)
        if self.with_attn:
            x = self.attn(x)
        return x


class SpatialEvidenceGate(nn.Module):
    def __init__(self, in_channels, hidden_channels=0):
        super().__init__()
        hidden_channels = int(hidden_channels)
        if hidden_channels > 0:
            self.net = nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
                Swish(),
                zero_module(nn.Conv2d(hidden_channels, 1, kernel_size=1)),
            )
        else:
            self.net = zero_module(nn.Conv2d(in_channels, 1, kernel_size=1))

    def forward(self, control_feature):
        return 2.0 * torch.sigmoid(self.net(control_feature))


class AdaptiveEvidenceGate(nn.Module):
    """Predict a zero-initialized per-sample gate-logit residual.

    The static per-injection logit remains the dataset-level scale prior. This
    module only predicts a bounded gate's residual logit from the current
    control feature and diffusion-time embedding. Zero-initializing the final
    layer makes the adaptive model start exactly at alpha=1 for every sample.
    """

    def __init__(
        self,
        in_channels,
        time_channels,
        hidden_channels=32,
        use_control=True,
        use_time=True,
    ):
        super().__init__()
        hidden_channels = int(hidden_channels)
        if hidden_channels <= 0:
            raise ValueError("adaptive gate hidden_channels must be positive")
        self.use_control = bool(use_control)
        self.use_time = bool(use_time)
        if not self.use_control and not self.use_time:
            raise ValueError("adaptive gate needs control features, time, or both")
        self.control_norm = nn.LayerNorm(in_channels) if self.use_control else None
        self.control_proj = (
            nn.Linear(in_channels, hidden_channels) if self.use_control else None
        )
        self.time_proj = (
            nn.Linear(time_channels, hidden_channels)
            if self.use_time and time_channels is not None else None
        )
        if self.use_time and self.time_proj is None:
            raise ValueError("time-conditioned adaptive gate requires time_channels")
        self.out = zero_module(nn.Linear(hidden_channels, 1))
        self.act = Swish()

    def forward(self, control_feature, time_embedding=None):
        hidden = None
        if self.control_proj is not None:
            pooled = control_feature.mean(dim=(2, 3))
            hidden = self.control_proj(self.control_norm(pooled))
        if self.time_proj is not None:
            if time_embedding is None:
                raise ValueError("adaptive gate requires a diffusion-time embedding")
            time_flat = time_embedding.reshape(time_embedding.shape[0], -1)
            time_hidden = self.time_proj(time_flat)
            hidden = time_hidden if hidden is None else hidden + time_hidden
        delta = self.out(self.act(hidden))
        return delta.view(delta.shape[0], 1, 1, 1)


class UNet(nn.Module):
    """SR3 UNet with a ControlNet-style copied down/mid branch and zero convs.

    The main RM input remains corrupted RGB plus noisy RGB. The control branch
    receives a separately supplied condition, so no hidden channel mixing is
    introduced into the pure RM ablations.
    """

    def __init__(
        self,
        in_channel=6,
        out_channel=3,
        inner_channel=32,
        norm_groups=32,
        channel_mults=(1, 2, 4, 8, 8),
        attn_res=(8,),
        res_blocks=3,
        dropout=0,
        with_noise_level_emb=True,
        image_size=(64, 256),
        attention_mode="height",
        control_condition_channels=3,
        control_gate_init=1.0,
        control_gate_mode="global",
        control_spatial_gate_hidden_channels=0,
        control_adaptive_gate_hidden_channels=32,
        control_adaptive_gate_delta_scale=1.0,
        control_adaptive_gate_conditioning="sample_time",
        control_adaptive_gate_activation="sigmoid2",
    ):
        super().__init__()
        self.attention_mode = str(attention_mode)
        self.control_condition_channels = int(control_condition_channels)
        self.control_gate = nn.Parameter(torch.tensor(float(control_gate_init)))
        self.control_gate_mode = str(control_gate_mode or "global").lower()
        valid_gate_modes = {"global", "per_scale", "adaptive", "spatial", "none"}
        if self.control_gate_mode not in valid_gate_modes:
            raise ValueError(f"Unknown true ControlNet gate mode: {self.control_gate_mode}")
        self._last_control_gate_stats = {}

        def has_scale_attention(res):
            if self.attention_mode in ("external", "original"):
                return res in attn_res
            if self.attention_mode in ("height", "height_aware", "current"):
                return res[0] in attn_res
            if self.attention_mode in ("mid_only", "none"):
                return False
            raise ValueError(f"Unknown attention_mode: {self.attention_mode}")

        if with_noise_level_emb:
            noise_level_channel = inner_channel
            self.noise_level_mlp = nn.Sequential(
                PositionalEncoding(inner_channel),
                nn.Linear(inner_channel, inner_channel * 4),
                Swish(),
                nn.Linear(inner_channel * 4, inner_channel),
            )
        else:
            noise_level_channel = None
            self.noise_level_mlp = None

        self.main_stem = nn.Conv2d(in_channel, inner_channel, kernel_size=3, padding=1)
        self.control_hint = nn.Conv2d(self.control_condition_channels, inner_channel, kernel_size=3, padding=1)
        self.control_zero_stem = zero_module(nn.Conv2d(inner_channel, inner_channel, kernel_size=1))
        control_injection_channels = [inner_channel]

        num_mults = len(channel_mults)
        pre_channel = inner_channel
        feat_channels = [pre_channel]
        now_res = list(image_size)
        downs = []
        control_downs = []
        zero_downs = []
        for ind in range(num_mults):
            is_last = ind == num_mults - 1
            use_attn = has_scale_attention(now_res)
            channel_mult = inner_channel * channel_mults[ind]
            for _ in range(res_blocks):
                downs.append(ResnetBlocWithAttn(
                    pre_channel, channel_mult, noise_level_emb_dim=noise_level_channel,
                    norm_groups=norm_groups, dropout=dropout, with_attn=use_attn))
                control_downs.append(ResnetBlocWithAttn(
                    pre_channel, channel_mult, noise_level_emb_dim=noise_level_channel,
                    norm_groups=norm_groups, dropout=dropout, with_attn=use_attn))
                feat_channels.append(channel_mult)
                pre_channel = channel_mult
                zero_downs.append(zero_module(nn.Conv2d(pre_channel, pre_channel, kernel_size=1)))
                control_injection_channels.append(pre_channel)
            if not is_last:
                downs.append(Downsample(pre_channel))
                control_downs.append(Downsample(pre_channel))
                feat_channels.append(pre_channel)
                zero_downs.append(zero_module(nn.Conv2d(pre_channel, pre_channel, kernel_size=1)))
                control_injection_channels.append(pre_channel)
                now_res[0] //= 2
                now_res[1] //= 2
        self.downs = nn.ModuleList(downs)
        self.control_downs = nn.ModuleList(control_downs)
        self.control_zero_downs = nn.ModuleList(zero_downs)

        self.mid = nn.ModuleList([
            ResnetBlocWithAttn(pre_channel, pre_channel, noise_level_emb_dim=noise_level_channel,
                               norm_groups=norm_groups, dropout=dropout, with_attn=True),
            ResnetBlocWithAttn(pre_channel, pre_channel, noise_level_emb_dim=noise_level_channel,
                               norm_groups=norm_groups, dropout=dropout, with_attn=False),
        ])
        self.control_mid = nn.ModuleList([
            ResnetBlocWithAttn(pre_channel, pre_channel, noise_level_emb_dim=noise_level_channel,
                               norm_groups=norm_groups, dropout=dropout, with_attn=True),
            ResnetBlocWithAttn(pre_channel, pre_channel, noise_level_emb_dim=noise_level_channel,
                               norm_groups=norm_groups, dropout=dropout, with_attn=False),
        ])
        self.control_zero_mid = nn.ModuleList([
            zero_module(nn.Conv2d(pre_channel, pre_channel, kernel_size=1)),
            zero_module(nn.Conv2d(pre_channel, pre_channel, kernel_size=1)),
        ])
        control_injection_channels.extend([pre_channel, pre_channel])
        self.control_injection_channels = tuple(control_injection_channels)
        if self.control_gate_mode in {"per_scale", "adaptive"}:
            self.control_scale_logits = nn.Parameter(torch.zeros(len(self.control_injection_channels)))
        if self.control_gate_mode == "adaptive":
            self.control_adaptive_gate_delta_scale = float(control_adaptive_gate_delta_scale)
            conditioning = str(control_adaptive_gate_conditioning).lower()
            conditioning_aliases = {
                "sample_time": (True, True),
                "sample+timestep": (True, True),
                "sample": (True, False),
                "timestep": (False, True),
                "time": (False, True),
            }
            if conditioning not in conditioning_aliases:
                raise ValueError(f"Unknown adaptive gate conditioning: {conditioning}")
            use_control, use_time = conditioning_aliases[conditioning]
            self.control_adaptive_gate_conditioning = conditioning
            self.control_adaptive_gate_activation = str(control_adaptive_gate_activation).lower()
            if self.control_adaptive_gate_activation not in {
                "sigmoid2",
                "softplus",
                "tanh1",
                "relu1",
                "hardsigmoid2",
                "softsign1",
                "hardtanh1",
                "elu1",
            }:
                raise ValueError(
                    f"Unknown adaptive gate activation: {self.control_adaptive_gate_activation}"
                )
            self.control_adaptive_gates = nn.ModuleList([
                AdaptiveEvidenceGate(
                    ch,
                    noise_level_channel,
                    hidden_channels=control_adaptive_gate_hidden_channels,
                    use_control=use_control,
                    use_time=use_time,
                )
                for ch in self.control_injection_channels
            ])
        if self.control_gate_mode == "spatial":
            self.control_spatial_gates = nn.ModuleList([
                SpatialEvidenceGate(ch, hidden_channels=control_spatial_gate_hidden_channels)
                for ch in self.control_injection_channels
            ])

        ups = []
        for ind in reversed(range(num_mults)):
            is_last = ind < 1
            use_attn = has_scale_attention(now_res)
            channel_mult = inner_channel * channel_mults[ind]
            for _ in range(res_blocks + 1):
                ups.append(ResnetBlocWithAttn(
                    pre_channel + feat_channels.pop(), channel_mult,
                    noise_level_emb_dim=noise_level_channel, norm_groups=norm_groups,
                    dropout=dropout, with_attn=use_attn))
                pre_channel = channel_mult
            if not is_last:
                ups.append(Upsample(pre_channel))
                now_res[0] *= 2
                now_res[1] *= 2
        self.ups = nn.ModuleList(ups)
        self.final_conv = Block(pre_channel, default(out_channel, in_channel), groups=norm_groups)

    def reset_control_zero_convs(self):
        zero_module(self.control_zero_stem)
        for module in self.control_zero_downs:
            zero_module(module)
        for module in self.control_zero_mid:
            zero_module(module)

    def initialize_control_from_main(self):
        for control_layer, main_layer in zip(self.control_downs, self.downs):
            control_layer.load_state_dict(main_layer.state_dict())
        for control_layer, main_layer in zip(self.control_mid, self.mid):
            control_layer.load_state_dict(main_layer.state_dict())
        self.reset_control_zero_convs()

    def _control_scale(self, index, control_feature, time_embedding=None):
        if self.control_gate_mode == "none":
            return 1.0
        if self.control_gate_mode == "global":
            return self.control_gate
        if self.control_gate_mode == "per_scale":
            return 2.0 * torch.sigmoid(self.control_scale_logits[index])
        if self.control_gate_mode == "adaptive":
            delta = self.control_adaptive_gates[index](control_feature, time_embedding)
            logit = self.control_scale_logits[index] + self.control_adaptive_gate_delta_scale * delta
            if self.control_adaptive_gate_activation == "sigmoid2":
                return 2.0 * torch.sigmoid(logit)
            if self.control_adaptive_gate_activation == "softplus":
                # softplus(inv_softplus(1) + 0) = 1, matching the sigmoid2 init.
                return F.softplus(logit + math.log(math.e - 1.0))
            if self.control_adaptive_gate_activation == "tanh1":
                return 1.0 + torch.tanh(logit)
            if self.control_adaptive_gate_activation == "relu1":
                return F.relu(1.0 + logit)
            if self.control_adaptive_gate_activation == "hardsigmoid2":
                return 2.0 * F.hardsigmoid(logit)
            if self.control_adaptive_gate_activation == "softsign1":
                return 1.0 + F.softsign(logit)
            if self.control_adaptive_gate_activation == "hardtanh1":
                return 1.0 + F.hardtanh(logit, min_val=-1.0, max_val=1.0)
            if self.control_adaptive_gate_activation == "elu1":
                return 1.0 + F.elu(logit)
            raise RuntimeError(
                f"Unhandled adaptive gate activation: {self.control_adaptive_gate_activation}"
            )
        if self.control_gate_mode == "spatial":
            return self.control_spatial_gates[index](control_feature)
        raise ValueError(f"Unknown true ControlNet gate mode: {self.control_gate_mode}")

    def _record_control_gate(self, index, gate):
        if not torch.is_tensor(gate):
            return
        gate_detached = gate.detach()
        prefix = f"gate_{index:02d}"
        self._last_control_gate_stats[f"{prefix}_mean"] = float(gate_detached.mean().item())
        self._last_control_gate_stats[f"{prefix}_var"] = float(gate_detached.var(unbiased=False).item())

    def _inject_control(self, x, residual, control_feature, time_embedding, index):
        gate = self._control_scale(index, control_feature, time_embedding)
        if self.control_gate_mode in {"adaptive", "spatial"}:
            self._record_control_gate(index, gate)
        return x + gate * residual

    def get_control_gate_metrics(self):
        metrics = {"ctrl_gate_mode": self.control_gate_mode}
        if self.control_gate_mode == "global":
            metrics["ctrl_gate_global"] = float(self.control_gate.detach().item())
        elif self.control_gate_mode == "per_scale":
            alpha = (2.0 * torch.sigmoid(self.control_scale_logits.detach())).float()
            metrics["ctrl_alpha_mean"] = float(alpha.mean().item())
            metrics["ctrl_alpha_min"] = float(alpha.min().item())
            metrics["ctrl_alpha_max"] = float(alpha.max().item())
            for i, value in enumerate(alpha.tolist()):
                metrics[f"ctrl_alpha_{i:02d}"] = float(value)
        elif self.control_gate_mode == "adaptive":
            base_alpha = (2.0 * torch.sigmoid(self.control_scale_logits.detach())).float()
            metrics["ctrl_base_alpha_mean"] = float(base_alpha.mean().item())
            metrics["ctrl_base_alpha_min"] = float(base_alpha.min().item())
            metrics["ctrl_base_alpha_max"] = float(base_alpha.max().item())
            metrics["ctrl_adaptive_conditioning"] = self.control_adaptive_gate_conditioning
            metrics["ctrl_adaptive_activation"] = self.control_adaptive_gate_activation
            means = [v for k, v in self._last_control_gate_stats.items() if k.endswith("_mean")]
            variances = [v for k, v in self._last_control_gate_stats.items() if k.endswith("_var")]
            if means:
                metrics["ctrl_adaptive_gate_mean"] = float(sum(means) / len(means))
                metrics["ctrl_adaptive_gate_min_mean"] = float(min(means))
                metrics["ctrl_adaptive_gate_max_mean"] = float(max(means))
            if variances:
                metrics["ctrl_adaptive_gate_batch_var"] = float(sum(variances) / len(variances))
                metrics["ctrl_adaptive_gate_max_batch_var"] = float(max(variances))
        elif self.control_gate_mode == "spatial" and self._last_control_gate_stats:
            means = [v for k, v in self._last_control_gate_stats.items() if k.endswith("_mean")]
            variances = [v for k, v in self._last_control_gate_stats.items() if k.endswith("_var")]
            if means:
                metrics["ctrl_spatial_gate_mean"] = float(sum(means) / len(means))
                metrics["ctrl_spatial_gate_min_mean"] = float(min(means))
                metrics["ctrl_spatial_gate_max_mean"] = float(max(means))
            if variances:
                metrics["ctrl_spatial_gate_var"] = float(sum(variances) / len(variances))
                metrics["ctrl_spatial_gate_max_var"] = float(max(variances))
        return metrics

    def forward(self, x, time, control_condition=None, return_aux=False):
        if control_condition is None:
            raise ValueError("sr3_true_controlnet requires control_condition in train and eval")
        if control_condition.shape[1] != self.control_condition_channels:
            raise ValueError(
                f"control_condition has {control_condition.shape[1]} channels, "
                f"expected {self.control_condition_channels}"
            )

        t = self.noise_level_mlp(time) if exists(self.noise_level_mlp) else None
        self._last_control_gate_stats = {}
        gate_index = 0
        x = self.main_stem(x)
        c = self.control_hint(control_condition)
        x = self._inject_control(x, self.control_zero_stem(c), c, t, gate_index)
        gate_index += 1

        feats = [x]
        for layer, control_layer, zero_layer in zip(self.downs, self.control_downs, self.control_zero_downs):
            x = layer(x, t) if isinstance(layer, ResnetBlocWithAttn) else layer(x)
            c = control_layer(c, t) if isinstance(control_layer, ResnetBlocWithAttn) else control_layer(c)
            x = self._inject_control(x, zero_layer(c), c, t, gate_index)
            gate_index += 1
            feats.append(x)

        for layer, control_layer, zero_layer in zip(self.mid, self.control_mid, self.control_zero_mid):
            x = layer(x, t) if isinstance(layer, ResnetBlocWithAttn) else layer(x)
            c = control_layer(c, t) if isinstance(control_layer, ResnetBlocWithAttn) else control_layer(c)
            x = self._inject_control(x, zero_layer(c), c, t, gate_index)
            gate_index += 1

        for layer in self.ups:
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(torch.cat((x, feats.pop()), dim=1), t)
            else:
                x = layer(x)

        pred_x0 = self.final_conv(x)
        if return_aux:
            return {"pred_x0": pred_x0}
        return pred_x0
