"""Run the public PyTorch Hub dog photograph through the published ResNet-18 head."""
from pathlib import Path
import argparse
import hashlib
import json

import PIL
from PIL import Image
import torch
import torchvision
from torchvision.models import resnet18, ResNet18_Weights

FILES = {
    "dog.jpg": ("https://raw.githubusercontent.com/pytorch/hub/3b54eaafd931b0c0f3ee2df391bb4be7ba6f1ca3/images/dog.jpg",
                "f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a"),
    "resnet18-f37072fd.pth": ("https://download.pytorch.org/models/resnet18-f37072fd.pth",
                "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"),
}

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    for name, (url, checksum) in FILES.items():
        path = args.cache / name
        if digest(path) != checksum:
            raise ValueError(f"Upstream file differs from the edition: {name}")
    torch.set_num_threads(1)
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=None).eval()
    model.load_state_dict(torch.load(args.cache / "resnet18-f37072fd.pth", weights_only=True, map_location="cpu"))
    with Image.open(args.cache / "dog.jpg") as image:
        source_size = image.size
        x = weights.transforms()(image.convert("RGB"))[None]
    with torch.no_grad():
        feature = torch.nn.Sequential(*list(model.children())[:-1])(x).flatten(1)
        raw_logits = model.fc(feature)
    classes = weights.meta["categories"]
    target = classes.index("Samoyed")
    h = feature.double().detach().requires_grad_(True)
    w = model.fc.weight.detach().double().requires_grad_(True)
    b = model.fc.bias.detach().double().requires_grad_(True)
    y = torch.tensor([target])
    def loss(value):
        return torch.nn.functional.cross_entropy(torch.nn.functional.linear(value, w, b), y)
    logits = torch.nn.functional.linear(h, w, b)
    value = loss(h)
    dx, dw, db = torch.autograd.grad(value, (h,w,b))
    with torch.no_grad():
        probability = logits.softmax(dim=1)
        seed = probability.clone()
        seed[0,target] -= 1
        j = dx.abs().argmax().item()
        slopes = w[:, j]
        mean_slope = (probability[0] * slopes).sum()
        curvature = (probability[0] * (slopes - mean_slope).square()).sum()
        e = torch.zeros_like(h)
        e[0,j] = 1.
        samples = []
        for step in [2.**(-k) for k in (0,1,2,3,4)]:
            diff = (loss(h+step*e)-value).item()
            samples.append([step,diff,abs(diff-step*dx[0,j].item())])
        errors = [(dx-seed@w).abs().max().item(),
                  (dw-seed.T@h).abs().max().item(),
                  (db-seed.squeeze(0)).abs().max().item()]
        assert max(errors)<1e-12
        summary = dict(torch=str(torch.__version__),torchvision=str(torchvision.__version__),pillow=PIL.__version__,
                       image_wh=source_size, status="eval FP32 feature extractor; FP64 classifier and differentiation",
                       nchw=list(x.shape), target=target, feature_coordinate_zero_based=j,
                       top=[(classes[k],probability[0,k].item()) for k in probability[0].argsort(descending=True)[:3].tolist()],
                       loss=value.item(),p_target=probability[0,target].item(),bias_gradient=db[target].item(),
                       h_j=h[0,j].item(),dh_j=dx[0,j].item(),dw_target_j=dw[target,j].item(),
                       coordinate_curvature=curvature.item(),half_curvature=0.5*curvature.item(),
                       max_abs_errors=errors, head_fp32_vs_fp64=(raw_logits.double()-logits).abs().max().item(),
                       step_diff_taylor=samples)
    print(json.dumps(summary,ensure_ascii=True,indent=2))

if __name__ == "__main__":
    main()
