"""Trace all conditional likelihoods on the existing six-token public sentence. Offline."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import torch
from tokenizers import Tokenizer
from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM

@torch.no_grad()
def run(cache):
    frozen = json.loads(Path(__file__).with_name('pretrained-trace.json').read_text('utf8'))
    for name, key in [('smol.safetensors','model.safetensors'), ('smol-config.json','config.json'),
                      ('smol-tokenizer.json','tokenizer.json')]:
        with (cache/name).open('rb') as inp:
            assert hashlib.file_digest(inp,'sha256').hexdigest() == frozen['sha256'][key]
    torch.set_num_threads(1)
    tok = Tokenizer.from_file(str(cache/'smol-tokenizer.json'))
    ids = tok.encode(frozen['sentence']).ids
    assert ids == frozen['ids']
    cfg = LlamaConfig.from_json_file(str(cache/'smol-config.json'))
    cfg._attn_implementation = 'eager'
    model = LlamaForCausalLM(cfg).eval()
    missing,extra = model.load_state_dict(load_file(str(cache/'smol.safetensors')),strict=False)
    assert set(missing) <= {'lm_head.weight'} and not extra
    model.tie_weights()
    x = torch.tensor([ids])
    whole = model(x, labels=x, use_cache=False)
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    block = model.model.layers[0]
    h = block.input_layernorm(model.model.embed_tokens(x))
    q = block.self_attn.q_proj(h).view(1,len(ids),9,64).transpose(1,2)
    co,si = model.model.rotary_emb(h,torch.arange(len(ids))[None,:])
    rq,_ = apply_rotary_pos_emb(q,q,co,si)
    a,b = q[0,0,-1,[0,32]].tolist()
    pos = len(ids)-1
    pair = rq[0,0,-1,[0,32]].tolist()
    assert math.isclose(pair[0],a*math.cos(pos)-b*math.sin(pos),abs_tol=2e-7)
    assert math.isclose(pair[1],b*math.cos(pos)+a*math.sin(pos),abs_tol=2e-7)
    rotation = dict(position=pos,components=[0,32],before=[a,b],after=pair)
    rows = []
    for i, actual in enumerate(ids[1:]):
        z = whole.logits[0,i].double()
        prefix = model(x[:,:i+1],use_cache=False).logits[0,-1].double()
        err = float((z-prefix).abs().max())
        assert torch.isfinite(prefix).all() and prefix.argmax() == z.argmax()
        lp = z.log_softmax(-1)
        best = int(lp.argmax())
        rows.append(dict(i=i,target=actual,p=float(lp[actual].exp()),nll=-float(lp[actual]),
                         highest=best,decoded=tok.decode([best]),rank=1+int((z>z[actual]).sum()),
                         max_error=err))
    mean = math.fsum(r['nll'] for r in rows)/len(rows)
    assert abs(mean-float(whole.loss))<2.e-5
    joint = math.prod(r['p'] for r in rows)
    assert math.isclose(joint**(-1/len(rows)),math.exp(mean))
    # Check causality again with double accumulation. The rotary tables in this
    # implementation are generated at fixed precision for either execution.
    model.double()
    all64 = model(x, use_cache=False).logits[0]
    for i,row in enumerate(rows):
        end64 = model(x[:,:i+1],use_cache=False).logits[0,-1]
        row['max_error64'] = float((all64[i]-end64).abs().max())
        torch.testing.assert_close(end64,all64[i],atol=1.e-9,rtol=1.e-10)
        assert int((all64[i]>all64[i,row['target']]).sum())+1 == row['rank']
    return dict(ids=ids,first_pair=rotation,rows=rows,mean=mean,conditional=joint,perplexity=math.exp(mean),
                native_loss=float(whole.loss),name_for_11914=tok.decode([11914]))
if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cache',type=Path)
    ap.add_argument('output',type=Path)
    args = ap.parse_args()
    args.output.write_text(json.dumps(run(args.cache),indent=2,ensure_ascii=False)+'\n',encoding='utf8')
