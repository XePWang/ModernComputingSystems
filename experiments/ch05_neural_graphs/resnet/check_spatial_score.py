"""Reconstruct two class scores from the 49 spatial sites of a published ResNet."""
import argparse
import json
from pathlib import Path
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import functional as tv

from check_classifier import FILES, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--crop", type=Path)
    parser.add_argument("--observations", type=Path)
    args = parser.parse_args()
    for name, (_, checksum) in FILES.items():
        if digest(args.cache / name) != checksum:
            raise ValueError(name)
    torch.set_num_threads(1)
    model = resnet18().eval()
    model.load_state_dict(torch.load(args.cache / "resnet18-f37072fd.pth", weights_only=True))
    weights = ResNet18_Weights.IMAGENET1K_V1
    recipe = weights.transforms()
    with Image.open(args.cache / "dog.jpg") as photo:
        rgb = photo.convert("RGB")
        crop = tv.center_crop(tv.resize(rgb, recipe.resize_size, recipe.interpolation,
                                        antialias=recipe.antialias), recipe.crop_size)
        if args.crop:
            crop.save(args.crop)
        x = recipe(rgb)[None]
    with torch.no_grad():
        features = torch.nn.Sequential(*list(model.children())[:-2])(x)[0].double()
        head = model.fc
        sam, fox = [weights.meta["categories"].index(k) for k in ("Samoyed", "Arctic fox")]
        weight = head.weight.double()
        bias = head.bias.double()
        by_class = torch.einsum("ck,khw->chw", weight[[sam, fox]], features)
        contrast = by_class[0] - by_class[1]
        scores = torch.nn.functional.linear(features.mean(dim=(1, 2)), weight, bias)
        margin = (scores[sam] - scores[fox]).item()
        difference = (bias[sam] - bias[fox]).item()
        assert abs(contrast.mean().item() + difference - margin) < 1.e-10
        def site(pos):
            row, col = divmod(int(pos), contrast.shape[-1])
            return [row, col, contrast[row, col].item()]
        report = dict(class_indices=[sam, fox], mean_contrast=contrast.mean().item(),
                      bias_contrast=difference, margin=margin, largest=site(contrast.argmax()),
                      smallest=site(contrast.argmin()), contrast=contrast.tolist(),
                      positive=int((contrast>0).sum()), logits=scores[[sam,fox]].tolist())
    raw = json.dumps(report, indent=2)
    if args.observations:
        args.observations.write_text(raw + "\n", encoding="utf8")
    print(raw)


if __name__ == "__main__":
    main()
