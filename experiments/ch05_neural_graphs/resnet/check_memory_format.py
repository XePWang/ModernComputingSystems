"""Observe logical indices, strides and layout conversions on the published ResNet-18."""
import argparse
import copy
import json
from pathlib import Path

from PIL import Image
import torch
import torchvision
from torchvision.models import ResNet18_Weights, resnet18

from check_classifier import FILES, digest


def describe(x):
    return dict(shape=list(x.shape), stride=list(x.stride()),
                contiguous=x.is_contiguous(),
                channels_last=x.is_contiguous(memory_format=torch.channels_last))


def run(model, x, round_trip=False):
    recorded = {}
    conversions = {}
    handles = []

    def capture(name):
        def hook(module, args, output):
            recorded[name] = describe(output)
            if name == "layer1" and round_trip:
                packed = output.contiguous()
                back = packed.contiguous(memory_format=torch.channels_last)
                conversions.update(original=describe(output), packed=describe(packed),
                                   restored=describe(back), bytes_per_tensor=output.numel() * output.element_size(),
                                   same_storage_on_matching_request=(
                                       output.contiguous(memory_format=torch.channels_last).data_ptr() == output.data_ptr()),
                                   copy_to_nchw=packed.data_ptr() != output.data_ptr(),
                                   copy_to_channels_last=back.data_ptr() != packed.data_ptr(),
                                   max_abs_difference=(output - back).abs().max().item())
                return back
        return hook

    layers = ["conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool"]
    for name in layers:
        handles.append(getattr(model, name).register_forward_hook(capture(name)))
    try:
        with torch.inference_mode():
            output = model(x)
    finally:
        for handle in handles:
            handle.remove()
    return output, recorded, conversions


def lowered_stem(model, image):
    """Compare explicit patches multiplied by the real kernels with the actual stem."""
    conv = model.conv1
    with torch.inference_mode():
        patches = torch.nn.functional.unfold(
            image, kernel_size=conv.kernel_size, stride=conv.stride, padding=conv.padding)
        windows = patches[0].T
        kernels = conv.weight.flatten(1)
        product = windows @ kernels.T
        actual = conv(image)[0].permute(1, 2, 0)
        h, w, _ = actual.shape
        assert torch.allclose(product.view(h, w, -1), actual, rtol=1.e-4, atol=1.e-4)
        p, q = h // 2, w // 2
        channel = actual[p, q].argmax().item()
        products = windows[p*w + q].double() * kernels[channel].double()
        pieces = products.reshape(3, *conv.kernel_size).sum(dim=(1, 2))
        return dict(patches_shape=list(patches.shape), windows_bytes=patches.numel()*patches.element_size(),
                    weights_shape=list(kernels.shape), output_shape=list(actual.shape),
                    output_pq=[p, q], row=p*w + q, max_channel_at_center=channel,
                    rgb_contributions_float64=pieces.tolist(), dot_float64=pieces.sum().item(),
                    gemm_float32=product[p*w + q, channel].item(), native_float32=actual[p, q, channel].item(),
                    entire_output_max_abs_difference=(product.view_as(actual) - actual).abs().max().item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    for name, (_, expected) in FILES.items():
        if digest(args.cache / name) != expected:
            raise ValueError(f"Asset hash mismatch for {name}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = resnet18(weights=None).eval()
    model.load_state_dict(torch.load(args.cache / "resnet18-f37072fd.pth",
                                     weights_only=True, map_location="cpu"))
    model_cl = copy.deepcopy(model).to(memory_format=torch.channels_last)
    with Image.open(args.cache / "dog.jpg") as im:
        x = ResNet18_Weights.IMAGENET1K_V1.transforms()(im.convert("RGB"))[None].contiguous()
    x_cl = x.contiguous(memory_format=torch.channels_last)
    index = (0, 1, 112, 112)

    def offset_and_value(t):
        predicted = sum(i * s for i, s in zip(index, t.stride()))
        actual = (t[index].data_ptr() - t.data_ptr()) // t.element_size()
        assert actual == predicted
        return dict(offset_in_elements=actual, offset_bytes=actual*t.element_size(),
                    value=t[index].item(), **describe(t))

    z, plain, _ = run(model, x)
    z_cl, channels, _ = run(model_cl, x_cl)
    z_rt, _, conversions = run(model_cl, x_cl, round_trip=True)
    assert torch.allclose(z, z_cl, atol=1e-4, rtol=1e-4)
    assert torch.equal(z_rt, z_cl)
    assert conversions["copy_to_nchw"] and conversions["copy_to_channels_last"]
    print(json.dumps(dict(torch=torch.__version__, torchvision=torchvision.__version__,
                          dtype=str(x.dtype), mkldnn_enabled=torch.backends.mkldnn.enabled,
                          threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                          index_nchw=index, input_default=offset_and_value(x),
                          input_channels_last=offset_and_value(x_cl),
                          feature_layouts_default=plain, feature_layouts_channels_last=channels,
                          forced_round_trip_after_layer1=conversions,
                          stem_explicit=lowered_stem(model, x),
                          argmaxes=[z.argmax().item(), z_cl.argmax().item(), z_rt.argmax().item()],
                          max_abs_logit_difference=(z-z_cl).abs().max().item(),
                          max_abs_logit_difference_round_trip=(z_rt-z_cl).abs().max().item()),
                     indent=2))


if __name__ == "__main__":
    main()
