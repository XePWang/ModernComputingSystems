
from pathlib import Path as _Path
_src = _Path(__file__).resolve().parent
_exp = _src.parents[1]

from safetensors import safe_open
from pathlib import Path
import torch,json,math
from tokenizers import Tokenizer
import torch.nn.functional as F
import sys
D=Path(sys.argv[1])
cfg=json.loads((D/'smol-config.json').read_bytes())
pfx=json.loads((_src/'prefix.json').read_bytes())
tok=Tokenizer.from_file(str(D/'smol-tokenizer.json'))
ids=tok.encode("This is a test sentence.").ids
assert ids==pfx['ids']
assert tok.decode([11914])==' grat'
with safe_open(D/'smol.safetensors',framework='pt') as f:
 assert cfg['tie_word_embeddings']
 def param(k):
  return f.get_tensor(k).double()
 E=param('model.embed_tokens.weight')
 def norm(x,w):
  return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+cfg["rms_norm_eps"])*w
 def proj(t,l,nh):
  return (t@l.T).reshape(t.size(0),nh,64).transpose(0,1)
 def rot(t):
  base=cfg["rope_theta"]**(-torch.arange(0,64,2,dtype=torch.float64)/64)
  a=torch.arange(t.size(1),dtype=t.dtype)[:,None]*base
  ra=t[:,:,:32]*a.cos()-t[:,:,32:]*a.sin()
  rb=t[:,:,:32]*a.sin()+t[:,:,32:]*a.cos()
  return torch.cat([ra,rb],-1)
 def run(ids):
  n=len(ids)
  x=E[ids]
  for k in range(cfg["num_hidden_layers"]):
   def w(z):
    return param("model.layers."+str(k)+"."+z+".weight")
   u=norm(x,w("input_layernorm"))
   q=proj(u,w("self_attn.q_proj"),9)
   if k==0 and n==6:
    gain=w("input_layernorm").float()
    uu=norm(x.float(),gain)
    qf=proj(uu,w("self_attn.q_proj").float(),9)
    print('before',qf[0,-1,[0,32]].tolist())
    print('after',rot(qf)[0,-1,[0,32]].tolist())
   q=rot(q)
   key=rot(proj(u,w("self_attn.k_proj"),3)).repeat_interleave(3,0)
   val=proj(u,w("self_attn.v_proj"),3).repeat_interleave(3,0)
   p=(q @ key.transpose(1,2)/8).masked_fill(torch.ones(n,n,dtype=torch.bool).triu(1),-torch.inf).softmax(-1)
   y=(p@val).transpose(0,1).reshape(n,576)
   x=x+y@w("self_attn.o_proj").T
   u=norm(x,w("post_attention_layernorm"))
   g=F.silu(u@w("mlp.gate_proj").T)*(u@w("mlp.up_proj").T)
   x=x+g@w("mlp.down_proj").T
  return norm(x,param("model.norm.weight"))@E.T
 z=run(ids)
 for r in pfx['rows']:
  i=r['i']
  t=ids[i+1]
  row=z[i]
  rk=int((row>row[t]).sum())+1
  y=run(ids[:i+1])[-1]
  err=(y-row).abs().max().item()
  predicted=tok.decode([row.argmax().item()])
  p=row.softmax(-1)[t].item()
  print(i,p,'fp32',r['p'],'score diff',err,'rank',rk,'top',repr(predicted))
  assert abs(p-r['p'])<1.e-5 and rk==r['rank'] and row.argmax().item()==r['highest'] and err<1.e-9
 P=math.prod(r['p'] for r in pfx['rows'])
 print("P",P,"ppl",P**(-.2),"loss",-math.log(P)/5)
