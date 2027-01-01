import torch
import torch.nn.functional as F


def visible_sobel_edge(corrupted_rgb, input_range="minus_one_one", normalize=4.0, eps=1e-12):
    """Visible edge from corrupted RGB only.

    The returned edge is a single-channel Sobel magnitude in [0, 1].
    """
    input_range = str(input_range or "minus_one_one").lower()
    if input_range in ("minus_one_one", "-1_1", "neg_one_one"):
        rgb = (corrupted_rgb.float() + 1.0) * 0.5
    elif input_range in ("zero_one", "0_1"):
        rgb = corrupted_rgb.float()
    else:
        raise ValueError(f"Unknown Sobel input_range={input_range}")
    rgb = rgb.clamp(0.0, 1.0)
    if rgb.shape[1] == 3:
        weight = rgb.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        gray = (rgb * weight).sum(dim=1, keepdim=True)
    elif rgb.shape[1] == 1:
        gray = rgb
    else:
        raise ValueError(f"visible_sobel_edge expects 1 or 3 channels, got {rgb.shape[1]}")

    kx = gray.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
    ky = gray.new_tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
    gray_pad = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    dx = F.conv2d(gray_pad, kx)
    dy = F.conv2d(gray_pad, ky)
    mag = torch.sqrt(dx * dx + dy * dy + float(eps))
    return (mag / float(normalize)).clamp(0.0, 1.0)


def build_corrupted_sobel_control(corrupted_rgb, sobel_norm=4.0, input_range="minus_one_one"):
    edge = visible_sobel_edge(corrupted_rgb, input_range=input_range, normalize=sobel_norm)
    return torch.cat([corrupted_rgb, edge.to(device=corrupted_rgb.device, dtype=corrupted_rgb.dtype)], dim=1)
