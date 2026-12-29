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
old=json.loads((Path(__file__).parent/'occlusion-observed.json').read_text())
out=[]
for lookup in [max,min]:
    grid=old['drop_grid_row_col']
    _,row,col=lookup((v,i,j) for i,line in enumerate(grid) for j,v in enumerate(line))
    l,r=old['starts'][row],old['starts'][col]
    base=x.clone()
    base[...,l:l+15,r:r+15]=0
    change=x-base
    def eval_at(t):
        img=(base+change*t).requires_grad_()
        z=model(img)
        v=z[0,s]-z[0,f]
        grad,=torch.autograd.grad(v,img)
        return [t,v.item(),float((grad.double()*change.double()).sum())]
    path_samples=[eval_at(k/128) for k in range(129)]
    est={n:sum(p[2] for p in path_samples[64//n::128//n])/n for n in [1,2,4,8,16,32,64]}
    out.append(dict(origin=[l,r],ends=[path_samples[0],path_samples[-1]],midpoint=est,samples=path_samples))
print(json.dumps(out,indent=2))
