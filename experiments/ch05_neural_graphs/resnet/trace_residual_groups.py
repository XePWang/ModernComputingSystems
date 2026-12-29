"""Who still needs a particular allocation at the loss? Run next to check_saved_storage.py."""
import json
from pathlib import Path
import sys
from collections import Counter
import torch
from torchvision.models import resnet18,ResNet18_Weights
from PIL import Image
from check_classifier import FILES,digest
from check_saved_storage import observe

root=Path(sys.argv[1])
for name,(_,expected) in FILES.items():
    assert digest(root/name)==expected
torch.set_num_threads(1)
model=resnet18(weights=None).eval()
model.load_state_dict(torch.load(root/"resnet18-f37072fd.pth",weights_only=True,map_location="cpu"))
with Image.open(root/"dog.jpg") as im:
    x=ResNet18_Weights.IMAGENET1K_V1.transforms()(im.convert("RGB"))[None]
groups=tuple("layer"+str(k) for k in range(1,5))
records=[]
for stages in [(), *[(g,) for g in groups],groups]:
    live={}
    phase=["stem"]
    handles=[]
    def enter(module,args,name):
        phase[0]=name
    def key(t):
        return t.untyped_storage().data_ptr()
    def observe_tensor(t):
        st=t.untyped_storage()
        if st.nbytes():
            obj=live.setdefault(key(t),dict(size=st.nbytes(),shape=list(t.shape),used=[]))
            obj["used"].append(phase[0])
        return t
    for name,mod in model.named_modules():
        if name:
            handles.append(mod.register_forward_pre_hook(lambda mod,args,n=name:enter(mod,args,n)))
    try:
        b,n,loss,grad=observe(model,x,stages,record=observe_tensor)
    finally:
        for h in handles:
            h.remove()
    assert n==len(live) and b==sum(v["size"] for v in live.values())
    records.append(dict(stages=stages,n=n,b=b,loss=loss,counts=dict(Counter(a["size"] for a in live.values())),details=list(live.values())))
print(json.dumps(records,indent=2))
