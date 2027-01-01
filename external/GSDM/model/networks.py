import functools
import importlib.util
import logging
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn import init
from torch.nn import modules
logger = logging.getLogger("base")
####################
# initialize
####################

def weights_init_normal(m, std=0.02):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        init.normal_(m.weight.data, 0.0, std)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find("Linear") != -1:
        init.normal_(m.weight.data, 0.0, std)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find("BatchNorm2d") != -1:
        init.normal_(m.weight.data, 1.0, std)
        init.constant_(m.bias.data, 0.0)


def weights_init_kaiming(m, scale=1):
    classname = m.__class__.__name__
    if classname.find("Conv2d") != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode="fan_in")
        m.weight.data *= scale
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find("Linear") != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode="fan_in")
        m.weight.data *= scale
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find("BatchNorm2d") != -1:
        init.constant_(m.weight.data, 1.0)
        init.constant_(m.bias.data, 0.0)


def weights_init_orthogonal(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        init.orthogonal_(m.weight.data, gain=1)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find("Linear") != -1:
        init.orthogonal_(m.weight.data, gain=1)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find("BatchNorm2d") != -1:
        init.constant_(m.weight.data, 1.0)
        init.constant_(m.bias.data, 0.0)


def init_weights(net, init_type="kaiming", scale=1, std=0.02):
    logger.info("Initialization method [{:s}]".format(init_type))
    if init_type == "normal":
        weights_init_normal_ = functools.partial(weights_init_normal, std=std)
        net.apply(weights_init_normal_)
    elif init_type == "kaiming":
        weights_init_kaiming_ = functools.partial(weights_init_kaiming, scale=scale)
        net.apply(weights_init_kaiming_)
    elif init_type == "orthogonal":
        net.apply(weights_init_orthogonal)
    else:
        raise NotImplementedError("initialization method [{:s}] not implemented".format(init_type))


####################
# define network
####################

class Conv_bn_block(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self._conv = torch.nn.Conv2d(*args, **kwargs)
        self._bn = torch.nn.BatchNorm2d(kwargs["out_channels"])

    def forward(self, input):
        return torch.nn.functional.elu(input=self._bn(self._conv(input)), alpha=1.0)


class Res_block(torch.nn.Module):
    def __init__(self, in_channels, cnum):
        super().__init__()
        self._conv1 = torch.nn.Conv2d(in_channels, cnum, kernel_size=3, stride=1, padding=2, dilation=2)
        self._conv2 = torch.nn.Conv2d(cnum, cnum, kernel_size=3, stride=1, padding=2, dilation=2)
        self._conv3 = torch.nn.Conv2d(cnum, in_channels, kernel_size=3, stride=1, padding=2, dilation=2)
        self._bn = torch.nn.BatchNorm2d(in_channels)

    def forward(self, x):
        xin = x
        x = torch.nn.functional.elu(self._conv1(x), alpha=1)
        x = torch.nn.functional.elu(self._conv2(x), alpha=1)
        x = self._conv3(x)
        x = torch.add(xin, x)
        x = torch.nn.functional.elu(self._bn(x), alpha=1)
        return x


def define_G(opt):
    """Build the paper Plain/VeRD networks; tensor operations follow the snapshot."""
    from .sr3_modules import diffusion
    model_opt = opt['model']
    kind = model_opt['which_model_G']
    if kind == 'sr3':
        from .sr3_modules import unet
        extra = {'attention_mode': str(model_opt['unet'].get('attention_mode', 'external'))}
    elif kind == 'sr3_true_controlnet':
        from .sr3_modules import unet_true_controlnet as unet
        control = model_opt['unet'].get('true_controlnet', {}) or {}
        extra = {
            'attention_mode': str(model_opt['unet'].get('attention_mode', 'height')),
            'control_condition_channels': int(control.get('condition_channels', 3)),
            'control_gate_init': float(control.get('gate_init', 1.0)),
            'control_gate_mode': str(control.get('gate_mode', 'global')),
            'control_spatial_gate_hidden_channels': int(control.get('spatial_gate_hidden_channels', 0)),
            'control_adaptive_gate_hidden_channels': int(control.get('adaptive_gate_hidden_channels', 32)),
            'control_adaptive_gate_delta_scale': float(control.get('adaptive_gate_delta_scale', 1.0)),
            'control_adaptive_gate_conditioning': str(control.get('adaptive_gate_conditioning', 'sample_time')),
            'control_adaptive_gate_activation': str(control.get('adaptive_gate_activation', 'sigmoid2')),
        }
    else:
        raise ValueError('Public factory supports sr3 and sr3_true_controlnet only: ' + kind)
    u = model_opt['unet']
    model = unet.UNet(
        in_channel=u['in_channel'], out_channel=u['out_channel'],
        norm_groups=u.get('norm_groups') or 32, inner_channel=u['inner_channel'],
        channel_mults=u['channel_multiplier'], attn_res=u['attn_res'],
        res_blocks=u['res_blocks'], dropout=u['dropout'],
        image_size=model_opt['diffusion']['image_size'], **extra,
    )
    net = diffusion.GaussianDiffusion(
        model, image_size=model_opt['diffusion']['image_size'],
        channels=model_opt['diffusion']['channels'],
        sampling_timesteps=model_opt['diffusion']['sampling_timesteps'],
        loss_type='l1', conditional=model_opt['diffusion']['conditional'],
        schedule_opt=model_opt['beta_schedule']['train'],
        single_stage_opt=opt.get('single_stage'), recognition_opt=opt.get('recognition'),
    )
    if opt['phase'] == 'train':
        init_weights(net, init_type='orthogonal')
        if kind == 'sr3_true_controlnet':
            net.denoise_fn.initialize_control_from_main()
    if opt['gpu_ids'] and opt['distributed']:
        assert torch.cuda.is_available()
        net = nn.DataParallel(net)
    return net
