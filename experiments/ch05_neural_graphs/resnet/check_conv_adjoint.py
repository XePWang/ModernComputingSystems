"""Pair the published image with the first convolution's actual upstream gradient."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

from check_classifier import FILES, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    for name, (_, checksum) in FILES.items():
        if digest(args.cache / name) != checksum:
            raise ValueError(f"Source changed: {name}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = resnet18(weights=None).eval()
    model.load_state_dict(torch.load(args.cache / "resnet18-f37072fd.pth", weights_only=True,
                                     map_location="cpu"))
    weights = ResNet18_Weights.IMAGENET1K_V1
    with Image.open(args.cache / "dog.jpg") as image:
        x = weights.transforms()(image.convert("RGB"))[None].requires_grad_(True)
    outputs = []
    def record_first_conv(module, arguments, result):
        outputs.append(result)
    token = model.conv1.register_forward_hook(record_first_conv)
    try:
        logits = model(x)
    finally:
        token.remove()
    target = weights.meta["categories"].index("Samoyed")
    loss = F.cross_entropy(logits, torch.tensor([target]))
    upstream, native_input_gradient = torch.autograd.grad(loss, (outputs[0], x))
    x64 = x.detach().double()
    w64 = model.conv1.weight.detach().double()
    g64 = upstream.detach().double()
    conv = model.conv1
    options = dict(stride=conv.stride, padding=conv.padding, dilation=conv.dilation, groups=conv.groups)
    y64 = F.conv2d(x64, w64, **options)
    short = F.conv_transpose2d(g64, w64, output_padding=0, **options)
    full = F.conv_transpose2d(g64, w64, output_padding=1, **options)
    lhs = (y64 * g64).sum().item()
    rhs = (x64 * full).sum().item()
    cropped_rhs = (x64[:, :, :-1, :-1] * short).sum().item()
    edge = (x64[:, :, -1, :] * full[:, :, -1, :]).sum().item()
    edge += (x64[:, :, :-1, -1] * full[:, :, :-1, -1]).sum().item()
    shorter_forward = F.conv2d(x64[:, :, :-1, :-1], w64, **options)
    shorter_lhs = (shorter_forward * g64).sum().item()
    shared = (short - full[:, :, :-1, :-1]).abs().max().item()
    assert y64.shape == g64.shape == shorter_forward.shape
    assert full.shape == x64.shape and short.shape == x64[:, :, :-1, :-1].shape
    assert max(abs(lhs-rhs), abs(shorter_lhs-cropped_rhs), abs((rhs-cropped_rhs)-edge), shared) < 1e-12
    observation = dict(torch=torch.__version__, torchvision=torchvision.__version__,
                       image_shape=list(x.shape), loss_fp32=loss.item(), target=target,
                       kernel_shape=list(w64.shape), conv_output_and_seed_shape=list(g64.shape),
                       seed_l2=g64.norm().item(), output_padding_0_shape=list(short.shape),
                       output_padding_1_shape=list(full.shape), adjoint_dot_forward=lhs,
                       adjoint_dot_transpose=rhs, absolute_error=abs(lhs-rhs),
                       dot_223_forward=shorter_lhs, dot_223_transpose=cropped_rhs,
                       common_223_region_max_abs_difference=shared,
                       boundary_dot_last_row_plus_nonoverlapping_last_column=edge,
                       full_input_gradient_l2=full.norm().item(),
                       last_row_l2=full[:, :, -1, :].norm().item(),
                       last_column_l2=full[:, :, :, -1].norm().item(),
                       nonzero_last_row=torch.count_nonzero(full[:, :, -1, :]).item(),
                       nonzero_last_column=torch.count_nonzero(full[:, :, :, -1]).item(),
                       fp32_autograd_vs_fp64_transpose_max_abs_difference=(
                           native_input_gradient.double()-full).abs().max().item())
    print(json.dumps(observation, indent=2))


if __name__ == "__main__":
    main()
