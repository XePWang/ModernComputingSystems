"""Check class margins and one off-diagonal Jacobian entry against the published photograph.

Run in the same environment as check_classifier.py. No network, training, or asset updates.
"""
import argparse
import json
import math
from pathlib import Path

from PIL import Image
import torch
from torchvision.models import resnet18, ResNet18_Weights

from check_classifier import FILES, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    cache = parser.parse_args().cache
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for name, (_, expected) in FILES.items():
        if digest(cache / name) != expected:
            raise ValueError(name)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = resnet18(weights=None).eval()
    model.load_state_dict(torch.load(cache / "resnet18-f37072fd.pth", map_location="cpu", weights_only=True))
    weights = ResNet18_Weights.IMAGENET1K_V1
    with torch.no_grad(), Image.open(cache / "dog.jpg") as im:
        image = weights.transforms()(im.convert("RGB"))[None]
        features = torch.nn.Sequential(*list(model.children())[:-1])(image).flatten(1)
        z = (features.double() @ model.fc.weight.double().T + model.fc.bias.double())[0]
        p = z.softmax(0)
        ids = z.argsort(descending=True)[:3]
        assert ids.tolist() == [258, 279, 270]
        a, b, _ = ids
        margin = float(z[a] - z[b])
        odds = float(p[a] / p[b])
        assert math.isclose(math.exp(margin), odds, rel_tol=1e-13)
        shifted_sum = float(torch.exp(z - z.max()).sum())
        nll = -math.log(float(p[a]))
        assert math.isclose(nll, math.log(shifted_sum), rel_tol=1e-13)
        assert math.isclose(nll, 0.12259507947886719, abs_tol=1e-11)
        # Keep the actual FP32 preactivations. Recompute statistics for one image.
        c = model.conv1(image)[0, 0].double()
        j = (56, 56)
        i = (0, 0)
        inv = (c.var(correction=0) + model.bn1.eps).rsqrt()
        q = (c - c.mean()) * inv
        scale = model.bn1.weight[0].double() * inv
        direct = -scale * (1 + q[j] * q[i]) / c.numel()
    v = c.detach().requires_grad_(True)
    y = torch.nn.functional.batch_norm(
        v[None, None], None, None, model.bn1.weight[:1].double().detach(),
        model.bn1.bias[:1].double().detach(), training=True, eps=model.bn1.eps)
    (grad,) = torch.autograd.grad(y[0, 0][j], v)
    assert math.isclose(float(grad[i]), float(direct), abs_tol=1e-14)
    assert abs(float(grad.sum())) < 1e-12
    # Reconstruct the three byte increments for one reference lane.
    def address(h, w, ch):
        return ((14 * h + w) * 256 + ch) * 4 // 8
    runs = [address(h, w, ch) for ch in (0, 128) for h in range(6, 9) for w in range(6, 9)]
    assert sorted({b - a for a, b in zip(runs, runs[1:])}) == [-3776, 128, 1536]
    print(json.dumps(dict(
        class_scores=[[int(k), weights.meta["categories"][k], float(z[k]), float(p[k])] for k in ids],
        margin=margin, odds=odds, remaining_probability=float(1 - p[ids].sum()),
        shifted_sum=shifted_sum, loss=nll, conv_corner=float(c[i]), conv_center=float(c[j]),
        standardized_corner=float(q[i]), standardized_center=float(q[j]),
        cross_derivative=float(direct), autograd=float(grad[i]), derivative_sum=float(grad.sum()),
        byte_offsets=runs), indent=2))


if __name__ == "__main__":
    main()
