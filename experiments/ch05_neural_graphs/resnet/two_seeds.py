from pathlib import Path
import sys
import json
import torch
import torch.nn.functional as F
from torchvision.models import resnet18,ResNet18_Weights
from check_classifier import FILES,digest
from PIL import Image
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
path=Path(sys.argv[1])
for name,(_,checksum) in FILES.items():
    if digest(path/name)!=checksum:
        raise ValueError(name)
weights=ResNet18_Weights.IMAGENET1K_V1
model=resnet18(weights=None).eval().requires_grad_(False)
model.load_state_dict(torch.load(path/'resnet18-f37072fd.pth',map_location='cpu',weights_only=True))
with Image.open(path/'dog.jpg') as im:
    x=weights.transforms()(im.convert('RGB')).unsqueeze(0)
s,f=[weights.meta['categories'].index(k) for k in ['Samoyed','Arctic fox']]
from check_block import after_block
v=model.layer1(model.maxpool(model.relu(model.bn1(model.conv1(x))))).requires_grad_()
block=model.layer2[0]
a=block.bn2(block.conv2(block.relu(block.bn1(block.conv1(v)))))
b=block.downsample(v)
z=after_block(model,(a+b).relu())
res={}
for name,scalar in [('margin',z[0,s]-z[0,f]),('loss',F.cross_entropy(z,torch.tensor([s])))]:
    seed,da,direct=torch.autograd.grad(scalar,(z,a,v),retain_graph=True)
    dv=[torch.autograd.grad(branch,v,da,retain_graph=True)[0] for branch in (a,b)]
    delta=(direct-sum(dv)).abs().max().item()
    res[name]=dict(scalar=scalar.item(),seed=seed[0,[s,f]].tolist(),main_skip_total=[t[0,42,14,6].item() for t in dv+[direct]],opposite=int((dv[0]*dv[1]<0).sum()),max_gap=delta)
print(json.dumps(res,indent=2))
