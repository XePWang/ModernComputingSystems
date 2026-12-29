"""Inspect a public pretrained checkpoint on Meta's published tokenizer test sentence.

torch 2.5.1, transformers 4.46.3, tokenizers 0.20.3, safetensors 0.5.2 (CPU).
The checkpoint is read as passive tensors, without running repository code.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

BASE = "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/"
FILES = {"smol-config.json":"config.json", "smol-tokenizer.json":"tokenizer.json", "smol.safetensors":"model.safetensors"}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("--architecture",type=Path, required=True)
    ap.add_argument("--generation",type=Path, required=True)
    args=ap.parse_args()
    hashes={}
    for local,remote in FILES.items():
        f=args.cache/local
        with f.open("rb") as fp:
            hashes[remote]=hashlib.file_digest(fp,"sha256").hexdigest()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    tokenizer=Tokenizer.from_file(str(args.cache/"smol-tokenizer.json"))
    cfg=LlamaConfig.from_json_file(str(args.cache/"smol-config.json"))
    cfg._attn_implementation="eager"
    net=LlamaForCausalLM(cfg).eval()
    weights=load_file(str(args.cache/"smol.safetensors"))
    missing,extra=net.load_state_dict(weights,strict=False)
    assert set(missing)<= {"lm_head.weight"} and not extra
    net.tie_weights()
    del weights
    phrase="This is a test sentence."
    e=tokenizer.encode(phrase)
    x=torch.tensor([e.ids])
    layer=net.model.layers[0]
    with torch.no_grad():
        prediction=net(x,output_attentions=True,use_cache=True)
        token_count=x.size(1)
        embedded=net.model.embed_tokens(x)
        z=layer.input_layernorm(embedded)
        a=layer.self_attn
        q=a.q_proj(z).view(1,token_count,a.num_heads,a.head_dim).transpose(1,2)
        k=a.k_proj(z).view(1,token_count,a.num_key_value_heads,a.head_dim).transpose(1,2)
        v=a.v_proj(z).view(1,token_count,a.num_key_value_heads,a.head_dim).transpose(1,2)
        cos,sin=net.model.rotary_emb(z,torch.arange(token_count)[None,:])
        qr,kr=apply_rotary_pos_emb(q,k,cos,sin)
        unmasked=qr@repeat_kv(kr,a.num_key_value_groups).transpose(-2,-1)/a.head_dim**.5
        mask=torch.ones(token_count,token_count,dtype=torch.bool).triu(1)
        prob=unmasked.masked_fill(mask,-torch.inf).softmax(-1)
        torch.testing.assert_close(prob,prediction.attentions[0])
        # Complete the first decoder block using its stored projection weights.
        grouped_value=repeat_kv(v,a.num_key_value_groups)
        mixed=(prob@grouped_value).transpose(1,2).reshape(1,token_count,-1)
        attn_residual=embedded+a.o_proj(mixed)
        ff_in=layer.post_attention_layernorm(attn_residual)
        gates,up=layer.mlp.gate_proj(ff_in),layer.mlp.up_proj(ff_in)
        product=F.silu(gates)*up
        block_out=attn_residual+layer.mlp.down_proj(product)
        ref_block=net.model(x,output_hidden_states=True,use_cache=False).hidden_states[1]
        torch.testing.assert_close(ref_block,block_out,rtol=1.e-5,atol=1.e-6)
        shifted_cos,shifted_sin=net.model.rotary_emb(z,torch.arange(token_count)[None,:]+3)
        sq,sk=apply_rotary_pos_emb(q,k,shifted_cos,shifted_sin)
        shifted=sq@repeat_kv(sk,a.num_key_value_groups).transpose(-2,-1)/a.head_dim**.5
        j=int(product[0,-1].abs().argmax())
        prior=net(x[:,:-1],use_cache=True)
        prefix_cache=prior.past_key_values
        stepped=net(x[:,-1:],past_key_values=prefix_cache,use_cache=True)
        torch.testing.assert_close(stepped.logits[0,-1],prediction.logits[0,-1],rtol=2.e-5,atol=4.e-5)
        p=prediction.logits[0,-1].double().softmax(0)
        qdraft=net(x[:,-1:]).logits[0,-1].double().softmax(0)
        common=torch.minimum(p,qdraft)
        accept=common.sum().item()
        residual=(p-qdraft).clamp_min(0)
        truth=common + (1-accept)*residual/residual.sum()
        assert torch.max(torch.abs(truth-p)).item()<1.e-14
        rows=[]
        for i in dict.fromkeys(torch.topk(p,5).indices.tolist() + [int((qdraft-p).argmax())]):
            rows.append({"id":i,"text":tokenizer.decode([i]),"target":p[i].item(),"proposal":qdraft[i].item(),
                         "accept_given_proposal":min(1.,(p[i]/qdraft[i]).item()),"residual_law":(residual[i]/residual.sum()).item()})
        targets=x[0,1:]
        per_pos=F.cross_entropy(prediction.logits[0,:-1],targets,reduction='none')
        xs={"sentence":phrase,"ids":e.ids,"tokens":e.tokens,
            "QKV_shapes":[list(y.shape) for y in (q,k,v)],"position5_head0_q_first4":q[0,0,-1,:4].tolist(),
            "position5_head0_rotated_q_first4":qr[0,0,-1,:4].tolist(),
            "position5_head0_dot_over_sqrt_d":unmasked[0,0,-1].tolist(),
            "position5_head0_attention":prob[0,0,-1].tolist(),
            "manual_attention_max_abs_error":(prob-prediction.attentions[0]).abs().max().item(),
            "all_positions_shifted_by_3_score_max_abs_change":(shifted-unmasked).abs().max().item(),
            "rms_input_last_token":embedded[0,-1].square().mean().sqrt().item(),
            "norm_gain_coordinate_zero":layer.input_layernorm.weight[0].item(),
            "rms_coordinate_zero_before_after":[embedded[0,-1,0].item(),z[0,-1,0].item()],
            "max_abs_swiglu_coordinate_last_token":{"index":j,"gate":gates[0,-1,j].item(),"up":up[0,-1,j].item(),
                    "silu_gate":F.silu(gates)[0,-1,j].item(),"product":product[0,-1,j].item()},
            "swiglu_all_values_last_token":product[0,-1].tolist(),
            "block_hidden_max_abs_error":(ref_block-block_out).abs().max().item(),
            "absolute_logits_difference_cache_vs_full":(stepped.logits[0,-1]-prediction.logits[0,-1]).abs().max().item(),
            "head0_attention":prob[0,0].tolist(),"ftype":"BF16 source weights widened to FP32; CPU, eager",
            "physical_params":sum(v.numel() for v in net.parameters()),"sha256":hashes}
        def bytes_cache(cache):
            return sum(t.numel()*t.element_size() for kv in cache for t in kv)
        nuc={}
        vals,idx=p.sort(descending=True)
        for coverage in (.9,.95):
            n=int((vals.cumsum(0)<coverage).sum())+1
            nuc[str(coverage)]={"retained_tokens":n,"joint_probability":vals[:n].sum().item(),
                                "joint_without_last":vals[:n-1].sum().item(),"last_id":idx[n-1].item()}
        gen={"sentence":phrase,"ids":e.ids,"target_ids":targets.tolist(),"shifted_nll":per_pos.tolist(),
             "mean_shifted_nll":per_pos.mean().item(),"top_target_and_largest_overproposal":rows,"nucleus":nuc,
             "proposal":"same frozen model conditioned only on final punctuation",
             "acceptance_mass":accept,"residual_mass":residual.sum().item(),"max_recovery_error":(truth-p).abs().max().item(),
             "cache_FP32_B_5_tokens":bytes_cache(prefix_cache),"cache_FP32_B_6_tokens":bytes_cache(stepped.past_key_values),
             "architecture_evidence":str(args.architecture.name)}
    # A real first optimizer step, freezing every tensor except the first input RMSNorm gain.
    # This parameter subset isolates AdamW's actual per-coordinate state without allocating
    # three optimizer tensors for every parameter.
    net.requires_grad_(False)
    gain=layer.input_layernorm.weight
    gain.requires_grad_(True)
    opt=torch.optim.AdamW([gain])
    before=gain.detach().clone()
    training=net(x,labels=x,use_cache=False)
    training.loss.backward()
    j=int(gain.grad.abs().argmax())
    g=gain.grad[j].item()
    opt.step()
    state=opt.state[gain]
    gen["adamw_first_step"]={"scope":"layer 0 input RMSNorm gain only, PyTorch default AdamW",
           "coordinate_zero_based":j,"loss":training.loss.item(),"grad":g,"before":before[j].item(),
           "after":gain[j].item(),"m":state["exp_avg"][j].item(),"v":state["exp_avg_sq"][j].item(),
           "lr":opt.param_groups[0]["lr"],"betas":opt.param_groups[0]["betas"],"eps":opt.param_groups[0]["eps"],
           "decay":opt.param_groups[0]["weight_decay"]}
    for dest,contents in [(args.architecture,xs),(args.generation,gen)]:
        dest.write_text(json.dumps(contents,indent=2,ensure_ascii=True)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
