"""Count distinct non-persistent storage saved across the forward/backward boundary."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image

from check_classifier import FILES, digest

def observe(model, x, stages, record=None):
    identity = lambda t: t.untyped_storage().data_ptr()
    persistent = {identity(t) for t in (*model.parameters(), *model.buffers(), x)}
    saved = {}
    def pack(t):
        if identity(t) not in persistent:
            if record is not None:
                record(t)
            saved[identity(t)] = t.untyped_storage().nbytes()
        return t
    model.zero_grad(set_to_none=True)
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
        a = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        for name in ("layer1","layer2","layer3","layer4"):
            module = getattr(model,name)
            a = checkpoint(module,a,use_reentrant=False) if name in stages else module(a)
        z = model.fc(model.avgpool(a).flatten(1))
        loss = torch.nn.functional.cross_entropy(z,torch.tensor([258]))
    loss.backward()
    return (sum(saved.values()),sum(n>0 for n in saved.values()),loss.item(),model.conv1.weight.grad.clone())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    path=p.parse_args().cache
    for name, (_, checksum) in FILES.items():
        assert digest(path/name)==checksum
    torch.set_num_threads(1)
    model=resnet18(weights=None).eval()
    model.load_state_dict(torch.load(path/"resnet18-f37072fd.pth",weights_only=True,map_location="cpu"))
    with Image.open(path/"dog.jpg") as image:
        x=ResNet18_Weights.IMAGENET1K_V1.transforms()(image.convert("RGB"))[None]
    records=[]
    reference=None
    for stages in [(),("layer3",),("layer1","layer2","layer3","layer4")]:
        n_bytes,n_storages,loss,grad=observe(model,x,stages)
        if reference is None:
            reference=grad
        err=(reference-grad).abs().max().item()
        assert err < 1.e-6
        records.append(dict(checkpointed=stages,nonpersistent_saved_bytes=n_bytes,
                            nonzero_storages=n_storages,loss=loss,conv1_max_abs_delta=err))
    print(json.dumps(records,indent=2))

if __name__=="__main__":
    main()
