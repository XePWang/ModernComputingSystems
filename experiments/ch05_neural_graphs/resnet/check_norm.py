"""Measure inference folding and the training-mode pullback of ResNet-18's first BN."""
import argparse
import json
from pathlib import Path

import PIL
import torch
import torchvision
from PIL import Image
from torch.nn.functional import batch_norm
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torchvision.models import ResNet18_Weights, resnet18

from check_classifier import FILES, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    for filename, (_, expected) in FILES.items():
        if digest(args.cache / filename) != expected:
            raise ValueError(f"Unexpected asset digest: {filename}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = resnet18(weights=None).cpu().float().eval()
    model.load_state_dict(torch.load(args.cache / "resnet18-f37072fd.pth",
                                     weights_only=True, map_location="cpu"))
    model.requires_grad_(False)
    weights = ResNet18_Weights.IMAGENET1K_V1
    with Image.open(args.cache / "dog.jpg") as im:
        image = weights.transforms()(im.convert("RGB")).unsqueeze(0)
    bn = model.bn1
    site = (0, 0, 56, 56)
    with torch.no_grad():
        conv = model.conv1(image)
        evaluated = bn(conv)
        folded_conv = fuse_conv_bn_eval(model.conv1, bn)
        folded = folded_conv(image)
        gamma, beta = bn.weight[0], bn.bias[0]
        scale = gamma * torch.rsqrt(bn.running_var[0] + bn.eps)
        bias = beta - bn.running_mean[0] * scale
        torch.testing.assert_close(folded_conv.weight[0], model.conv1.weight[0] * scale)
        torch.testing.assert_close(folded_conv.bias[0], bias)
        torch.testing.assert_close(evaluated, folded, atol=8e-6, rtol=5e-6)
        site_input = conv[site]
        training = batch_norm(conv, None, None, bn.weight, bn.bias, training=True, eps=bn.eps)
    # Keep the same convolution values, then accumulate a single channel in FP64.
    z = conv[0, 0].double().reshape(-1).requires_grad_()
    n = z.numel()
    j = site[2] * conv.shape[3] + site[3]
    mean = z.mean()
    var = z.var(correction=0)
    inv_std = torch.rsqrt(var + bn.eps)
    q = (z - mean) * inv_std
    y = batch_norm(z.view(1, 1, -1), None, None, gamma.double().view(1),
                   beta.double().view(1), training=True, eps=bn.eps).flatten()
    single_grad, = torch.autograd.grad(y[j], z, retain_graph=True)
    mean_grad, = torch.autograd.grad(y.mean(), z)
    seed = torch.zeros_like(z)
    seed[j] = 1
    analytic = gamma.double() * inv_std * (seed - 1 / n - q[j] * q / n)
    torch.testing.assert_close(single_grad, analytic, rtol=2e-12, atol=1e-14)
    torch.testing.assert_close(y.mean(), beta.double(), rtol=0, atol=2e-14)
    torch.testing.assert_close(mean_grad, torch.zeros_like(z), rtol=0, atol=1e-14)
    torch.testing.assert_close(y[j], training[site].double(), rtol=1e-5, atol=2e-6)
    report = {
        "versions": {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
                     "pillow": PIL.__version__},
        "asset_sha256": {name: s for name, (_, s) in FILES.items()},
        "geometry": {"output_nchw": list(conv.shape), "coordinate_nchw_zero_based": list(site),
                     "channel_sample_count": n},
        "forward_precision": "FP32, CPU, 1 intra-op thread and 1 inter-op thread",
        "inference": {"gamma": gamma.item(), "beta": beta.item(), "eps": bn.eps,
                      "running_mean": bn.running_mean[0].item(), "running_var": bn.running_var[0].item(),
                      "conv_preactivation": site_input.item(), "bn": evaluated[site].item(),
                      "fold_scale": scale.item(), "fold_bias": bias.item(),
                      "point_affine": (site_input * scale + bias).item(), "folded_conv": folded[site].item(),
                      "max_absolute_error_all_outputs": (evaluated - folded).abs().max().item()},
        "training": {"channel_mean": mean.item(), "channel_variance_divisor_n": var.item(),
                     "bn_at_site_fp32": training[site].item(), "bn_at_site_fp64": y[j].item(),
                     "fp32_output_channel_mean": training[0, 0].mean().item()},
        "pullback_fp64": {"training_output_channel_mean": y.mean().item(),
                          "gradient_of_channel_mean_max_abs": mean_grad.abs().max().item(),
                          "single_output_self_derivative": single_grad[j].item(),
                          "single_output_wrt_input_site_0_0": single_grad[0].item(),
                          "single_output_gradient_sum": single_grad.sum().item(),
                          "single_output_analytic_vs_autograd_max_abs": (single_grad - analytic).abs().max().item()},
    }
    encoded = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()
