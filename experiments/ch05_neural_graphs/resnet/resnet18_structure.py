"""Recompute torchvision 0.20.1 ResNet-18 geometry from Table 1 and resnet.py.

Usage: python resnet18_structure.py [--weights resnet18-f37072fd.pth]
                                    [--footprint output.pdf]
The arithmetic uses only the standard library. PDF output requires PyMuPDF.
"""
import argparse
from collections import Counter, OrderedDict
import hashlib
import io
import math
from pathlib import Path
import pickle
import zipfile


WEIGHT_DIGEST = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def extent(length, kernel, stride, padding):
    return (length + 2 * padding - kernel) // stride + 1


def window(index, kernel=7, stride=2, padding=3):
    start = stride * index - padding
    return [start + tap for tap in range(kernel)]


def build_inventory():
    """Order and dimensions follow torchvision.models.resnet.BasicBlock."""
    shapes = {}
    stages = []

    def conv_bn(prefix, bn, incoming, outgoing, kernel, side):
        shape = (outgoing, incoming, kernel, kernel)
        shapes[prefix + ".weight"] = shape
        shapes[bn + ".weight"] = (outgoing,)
        shapes[bn + ".bias"] = (outgoing,)
        return math.prod(shape) * side**2

    side = extent(224, 7, 2, 3)
    macs = conv_bn("conv1", "bn1", 3, 64, 7, side)
    stages.append(("stem", side, 64, macs))
    side = extent(side, 3, 2, 1)
    incoming = 64
    for layer, outgoing in enumerate((64, 128, 256, 512), start=1):
        layer_macs = 0
        for block in range(2):
            projection = incoming != outgoing
            side = extent(side, 3, 2 if projection else 1, 1)
            prefix = f"layer{layer}.{block}."
            layer_macs += conv_bn(prefix + "conv1", prefix + "bn1", incoming, outgoing, 3, side)
            layer_macs += conv_bn(prefix + "conv2", prefix + "bn2", outgoing, outgoing, 3, side)
            if projection:
                layer_macs += conv_bn(prefix + "downsample.0", prefix + "downsample.1", incoming, outgoing, 1, side)
            incoming = outgoing
        stages.append((f"layer{layer}", side, outgoing, layer_macs))
    shapes["fc.weight"] = (1000, incoming)
    shapes["fc.bias"] = (1000,)
    stages.append(("fc", 1, 1000, 1000 * incoming))
    return shapes, stages


class WeightShapes(pickle.Unpickler):
    """Read shapes, never tensor contents, from the one digest-checked official ZIP."""

    def find_class(self, module, name):
        factories = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch", "FloatStorage"): "float",
            ("torch._utils", "_rebuild_tensor_v2"): lambda storage, offset, size, stride, *rest: tuple(size),
            ("torch._utils", "_rebuild_parameter"): lambda shape, *rest: shape,
        }
        if (module, name) not in factories:
            raise ValueError(f"Unknown checkpoint constructor {module}.{name}")
        return factories[module, name]

    def persistent_load(self, pid):
        if not isinstance(pid, tuple) or pid[:2] != ("storage", "float"):
            raise ValueError("Unexpected storage reference")
        return None


def verify_checkpoint(path, expected):
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != WEIGHT_DIGEST:
        raise ValueError(f"Unexpected SHA-256: {actual}")
    with zipfile.ZipFile(path) as archive:
        metadata = WeightShapes(io.BytesIO(archive.read("archive/data.pkl"))).load()
    trainable = {name: shape for name, shape in metadata.items()
                 if name.endswith((".weight", ".bias"))}
    if trainable != expected:
        raise ValueError("Checkpoint parameter names or shapes differ from the calculated inventory")
    print(f"weights: {len(trainable)} trainable tensor shapes verified; SHA-256 {actual}")


def draw_footprints(path):
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=570, height=218)
    font = pymupdf.Font(fontname="helv")
    page.insert_font(fontname="GraphSans", fontbuffer=font.buffer)
    ink = (0.10, 0.18, 0.24)
    valid = (0.40, 0.72, 0.78)
    padding = (0.91, 0.92, 0.92)
    line = (0.52, 0.57, 0.59)

    def text(x, y, label, size, center=False):
        if center:
            x -= font.text_length(label, fontsize=size) / 2
        page.insert_text((x, y), label, fontsize=size, fontname="GraphSans", color=ink)

    def square(x, y, size, fill, edge, width):
        page.draw_rect((x, y, x + size, y + size), color=edge, fill=fill, width=width)

    square(135, 8, 11, valid, line, 0.5)
    text(153, 18, "image sample", 11)
    square(257, 8, 11, padding, line, 0.5)
    text(275, 18, "zero padding", 11)
    for panel, output in enumerate((0, 56, 111)):
        x = 35 + panel * 187
        y = 52
        size = 17
        axis = window(output)
        text(x + 3.5 * size, 41, f"output ({output}, {output})", 13, True)
        for row, r in enumerate(axis):
            for column, c in enumerate(axis):
                color = valid if 0 <= r < 224 and 0 <= c < 224 else padding
                square(x + column * size, y + row * size, size, color, line, 0.45)
        count = sum(0 <= coordinate < 224 for coordinate in axis) ** 2
        text(x + 3.5 * size, 190, f"input axis: {axis[0]} to {axis[-1]}", 11, True)
        text(x + 3.5 * size, 207, f"{count} pixels, {3 * count} values", 11, True)
    doc.set_metadata({"title": "ResNet-18 stem: valid input positions in three windows"})
    doc.subset_fonts()
    doc.save(path, deflate=True, garbage=4)
    doc.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--footprint", type=Path)
    args = parser.parse_args()
    shapes, stages = build_inventory()
    print("stage   HxW    C      output values   parameters      conv+linear MACs")
    total_macs = 0
    for stage, side, planes, macs in stages:
        prefix = ("conv1.", "bn1.") if stage == "stem" else (stage + ".",)
        params = sum(math.prod(shape) for name, shape in shapes.items() if name.startswith(prefix))
        print(f"{stage:6}  {side:3}  {planes:4}       {side**2 * planes:7}    {params:9}        {macs:10}")
        total_macs += macs
    n_params = sum(math.prod(shape) for shape in shapes.values())
    assert n_params == 11_689_512
    side = stages[0][1]
    valid = [sum(0 <= point < 224 for point in window(index)) for index in range(side)]
    print("total trainable parameters:", n_params)
    print("total conv+linear MACs:", total_macs)
    print("axis histogram (number of valid coordinates: windows):", sorted(Counter(valid).items()))
    print("stem: nominal MACs", stages[0][3], "MACs on non-padding positions", sum(valid)**2 * 3 * 64)
    if args.weights:
        verify_checkpoint(args.weights, shapes)
    if args.footprint:
        draw_footprints(args.footprint)


if __name__ == "__main__":
    main()
