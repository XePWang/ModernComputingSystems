"""Measure the two input cotangents of layer2.0 on the official PyTorch Hub photo."""
import argparse
import json
from pathlib import Path

import PIL
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision
from torchvision.models import ResNet18_Weights, resnet18

from check_classifier import FILES, digest


def after_block(model, value):
    value = model.layer2[1](value)
    value = model.layer3(value)
    value = model.layer4(value)
    return model.fc(model.avgpool(value).flatten(1))


def max_difference(left, right):
    return (left - right).abs().max().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="local image and model files")
    parser.add_argument("--output", type=Path, help="save the observation as UTF-8 JSON")
    args = parser.parse_args()
    for name, (_, expected) in FILES.items():
        if digest(args.cache / name) != expected:
            raise ValueError(f"Unexpected asset digest: {name}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=None).to(dtype=torch.float32, device="cpu").eval()
    model.load_state_dict(torch.load(args.cache / "resnet18-f37072fd.pth",
                                    weights_only=True, map_location="cpu"))
    model.requires_grad_(False)
    with Image.open(args.cache / "dog.jpg") as im:
        image = weights.transforms()(im.convert("RGB")).unsqueeze(0)
    classes = weights.meta["categories"]
    target = torch.tensor([classes.index("Samoyed")])
    with torch.no_grad():
        original_logits = model(image)
        prefix = model.maxpool(model.relu(model.bn1(model.conv1(image))))
        features = model.layer1(prefix)

    block = model.layer2[0]
    reference_input = features.detach().requires_grad_()
    reference_output = block(reference_input)
    reference_logits = after_block(model, reference_output)
    reference_loss = F.cross_entropy(reference_logits, target)
    reference_grad, = torch.autograd.grad(reference_loss, reference_input)

    branch_input = features.detach().requires_grad_()
    main_path = block.relu(block.bn1(block.conv1(branch_input)))
    main_path = block.bn2(block.conv2(main_path))
    shortcut = block.downsample(branch_input)
    before_relu = main_path + shortcut
    merged_output = torch.relu(before_relu)
    branch_logits = after_block(model, merged_output)
    branch_loss = F.cross_entropy(branch_logits, target)
    upstream, = torch.autograd.grad(branch_loss, merged_output)
    gate = before_relu.detach() > 0
    seed = upstream * gate
    main_grad, = torch.autograd.grad(main_path, branch_input, grad_outputs=seed)
    skip_grad, = torch.autograd.grad(shortcut, branch_input, grad_outputs=seed)
    total = main_grad + skip_grad
    skip_even = torch.count_nonzero(skip_grad[:, :, ::2, ::2]).item()
    skip_other = torch.count_nonzero(skip_grad).item() - skip_even
    assert skip_other == 0, "The stride-2 1x1 shortcut samples only even input rows and columns"
    errors = {
        "standard_vs_explicit_block_output": max_difference(reference_output, merged_output),
        "full_model_vs_reference_logits": max_difference(original_logits, reference_logits),
        "full_model_vs_explicit_logits": max_difference(original_logits, branch_logits),
        "standard_vs_sum_input_cotangents": max_difference(reference_grad, total),
    }
    torch.testing.assert_close(original_logits, branch_logits, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(reference_output, merged_output, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(reference_grad, total, rtol=1e-5, atol=1e-8)
    opposing = ((main_grad > 0) & (skip_grad < 0)) | ((main_grad < 0) & (skip_grad > 0))
    if not opposing.any():
        raise ValueError("No input coordinate has strictly opposite nonzero cotangents")
    score = torch.minimum(main_grad.abs(), skip_grad.abs()).masked_fill(~opposing, -1)
    coord = tuple(i.item() for i in torch.unravel_index(score.flatten().argmax(), total.shape))
    result = {
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "pillow": PIL.__version__,
        "numerics": "CPU float32, eval, one intra-op and one inter-op thread",
        "asset_sha256": {name: checksum for name, (_, checksum) in FILES.items()},
        "block": "layer2.0",
        "target_index": int(target[0]),
        "target_category": "Samoyed",
        "loss": reference_loss.item(),
        "input_nchw": list(features.shape),
        "output_nchw": list(merged_output.shape),
        "positive_before_relu": int(gate.sum()),
        "exactly_zero_before_relu": int((before_relu.detach() == 0).sum()),
        "output_element_count": gate.numel(),
        "input_coordinates_with_opposing_signs": int(opposing.sum()),
        "nonzero_shortcut_grad_on_even_row_even_col": skip_even,
        "nonzero_shortcut_grad_elsewhere": skip_other,
        "coordinate_rule": "opposite nonzero signs; maximize min(abs(main),abs(shortcut)); first NCHW tie",
        "input_coordinate_zero_based_nchw": list(coord),
        "input_gradient_main": main_grad[coord].item(),
        "input_gradient_shortcut": skip_grad[coord].item(),
        "input_gradient_sum": total[coord].item(),
        "input_gradient_standard": reference_grad[coord].item(),
        "max_absolute_errors": errors,
    }
    blob = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(blob, encoding="utf8")
    print(blob, end="")


if __name__ == "__main__":
    main()
