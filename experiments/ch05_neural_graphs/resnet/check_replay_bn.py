"""Track one training batch through a stateful residual group with and without replay."""
import argparse
import json
from pathlib import Path

from PIL import Image
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.checkpoint import checkpoint
from torchvision.models import ResNet18_Weights, resnet18

from check_classifier import FILES, digest


def norm_state(layer):
    return {
        "count": int(layer.num_batches_tracked),
        "running_mean": layer.running_mean[0].item(),
        "running_variance": layer.running_var[0].item(),
    }


def trial(weights, picture, replay):
    net = resnet18(weights=None)
    net.load_state_dict(weights)
    net.train()
    layer = net.layer1[0].bn1
    observations = {"momentum": layer.momentum, "before": norm_state(layer)}
    inputs = []

    def observe(module, arguments):
        a = arguments[0].detach()[:, 0].double()
        inputs.append({"count": a.numel(), "mean": a.mean().item(),
                       "unbiased_variance": a.var(correction=1).item()})

    hook = layer.register_forward_pre_hook(observe)
    x = net.maxpool(net.relu(net.bn1(net.conv1(picture))))
    x = checkpoint(net.layer1, x, use_reentrant=True) if replay else net.layer1(x)
    x = net.layer4(net.layer3(net.layer2(x)))
    logits = net.fc(net.avgpool(x).flatten(1))
    loss = F.cross_entropy(logits, torch.tensor([258]))
    observations.update(after_forward=norm_state(layer), train_score=logits[0, 258].item(),
                        loss=loss.item())
    loss.backward()
    hook.remove()
    observations.update(after_backward=norm_state(layer), calls=inputs,
                        channel_zero_gamma_gradient=layer.weight.grad[0].item())
    net.eval()
    with torch.no_grad():
        scores = net(picture)[0]
    observations.update(eval_score=scores[258].item(),
                        eval_probability=scores.softmax(dim=0)[258].item())
    return observations, layer.weight.grad.clone(), net.conv1.weight.grad.clone()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    hashes = {file: digest(args.cache / file) for file in FILES}
    assert all(value == FILES[file][1] for file, value in hashes.items())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    weights = torch.load(args.cache / "resnet18-f37072fd.pth", weights_only=True,
                         map_location="cpu")
    with Image.open(args.cache / "dog.jpg") as image:
        picture = ResNet18_Weights.IMAGENET1K_V1.transforms()(image.convert("RGB"))[None]
    normal, gamma0, kernel0 = trial(weights, picture, False)
    replay, gamma1, kernel1 = trial(weights, picture, True)
    assert normal["calls"] == replay["calls"][:1] == replay["calls"][1:]
    assert normal["before"] == replay["before"]
    assert normal["after_forward"] == normal["after_backward"] == replay["after_forward"]
    assert replay["after_backward"]["count"] == normal["after_backward"]["count"] + 1
    for case in (normal, replay):
        observed = case["calls"][0]
        state = case["before"]
        for _ in case["calls"]:
            state = {"running_mean": .9 * state["running_mean"] + .1 * observed["mean"],
                     "running_variance": .9 * state["running_variance"] +
                                         .1 * observed["unbiased_variance"]}
        for k in state:
            assert abs(state[k] - case["after_backward"][k]) < 1.e-6
    torch.testing.assert_close(gamma0, gamma1)
    torch.testing.assert_close(kernel0, kernel1)
    result = {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
              "asset_sha256": hashes, "tracked_layer": "layer1.0.bn1", "channel": 0,
              "dtype": "float32", "training_images": 1, "optimizer_steps": 0,
              "target": 258, "ordinary": normal, "reentrant_layer1": replay,
              "max_abs_diff_gamma_gradient": (gamma0 - gamma1).abs().max().item(),
              "max_abs_diff_conv1_weight_gradient": (kernel0 - kernel1).abs().max().item()}
    blob = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(blob, encoding="utf8")
    print(blob, end="")


if __name__ == "__main__":
    main()
