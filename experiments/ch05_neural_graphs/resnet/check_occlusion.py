"""Measure pairwise class-score changes for the Captum tutorial's occlusion geometry."""
import argparse
import itertools
import json
import math
from pathlib import Path

from PIL import Image
import torch
from torchvision.models import ResNet18_Weights, resnet18

from check_classifier import FILES, digest


def describe(logits, classes):
    probability = logits.softmax(dim=0)
    indices = [258, 279, 270]  # Samoyed, Arctic fox, white wolf
    assert [classes[i] for i in indices] == ["Samoyed", "Arctic fox", "white wolf"]
    return {"margin": (logits[258] - logits[279]).item(),
            "class_logits": {classes[i]: logits[i].item() for i in indices},
            "class_probabilities": {classes[i]: probability[i].item() for i in indices},
            "top_class": classes[int(logits.argmax())]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    checksums = {name: digest(args.cache / name) for name in FILES}
    assert all(value == FILES[name][1] for name, value in checksums.items())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    weights = ResNet18_Weights.IMAGENET1K_V1
    with Image.open(args.cache / "dog.jpg") as photo:
        sample = weights.transforms()(photo.convert("RGB"))[None]
    model = resnet18().eval()
    model.load_state_dict(torch.load(args.cache / "resnet18-f37072fd.pth", weights_only=True))
    assert sample.shape == (1, 3, 224, 224)
    size, stride = 15, 8
    starts = [stride * j for j in range(math.ceil((224 - size) / stride) + 1)]
    windows = list(itertools.product(starts, starts))
    classes = weights.meta["categories"]
    with torch.inference_mode():
        initial = describe(model(sample)[0], classes)
        reports = []
        for row,col in windows:
            masked = sample.clone()
            end = [min(row+size, 224), min(col+size, 224)]
            masked[:, :, row:end[0], col:end[1]] = 0.
            result = describe(model(masked)[0], classes)
            result.update(start=[row, col], stop=end, drop=initial["margin"] - result["margin"])
            reports.append(result)
    grid = [[reports[r * len(starts) + c]["drop"] for c in range(len(starts))]
            for r in range(len(starts))]
    data = {"assets": checksums, "layout": "three-channel window, zero in standardized RGB",
            "torch": str(torch.__version__), "window_size": size, "stride": stride,
            "starts": starts, "count": len(windows), "original": initial,
            "maximum_drop": max(reports, key=lambda a:a["drop"]),
            "minimum_drop": min(reports, key=lambda a:a["drop"]),
            "background": reports[windows.index((0, 200))],
            "top_samoyed_count": sum(r["top_class"] == "Samoyed" for r in reports),
            "drop_grid_row_col": grid}
    args.json.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print(json.dumps({k:v for k,v in data.items() if k not in {"drop_grid_row_col","starts"}},
                     indent=2))


if __name__ == "__main__":
    main()
