"""Check one pretrained SmolLM2 attention VJP and the six positions of a KV cache.

Supply the local model files listed in inputs.json.
The local derivative is over the rotated Q/K row and the value head, before W_O.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


def central_difference(function, value, index, increment):
    left, right = value.detach().clone(), value.detach().clone()
    left[index] -= increment
    right[index] += increment
    return float((function(right) - function(left)) / (2 * increment))


def run(cache):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    path = cache / "smol.safetensors"
    with path.open("rb") as src:
        weight_digest = hashlib.file_digest(src, "sha256").hexdigest()
    assert weight_digest == "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"
    config = LlamaConfig.from_json_file(str(cache / "smol-config.json"))
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config)
    missing, extra = model.load_state_dict(load_file(str(path)), strict=False)
    assert set(missing) <= {"lm_head.weight"} and not extra
    model.tie_weights()
    model.eval().requires_grad_(False)
    ids = Tokenizer.from_file(str(cache / "smol-tokenizer.json")).encode("This is a test sentence.").ids
    assert ids == [1348, 314, 253, 1028, 6330, 30]
    tokens = torch.tensor([ids])
    n = len(ids)
    decoder = model.model.layers[0]
    attn = decoder.self_attn
    mixed_input = []
    hook = attn.o_proj.register_forward_pre_hook(lambda _, args: mixed_input.append(args[0].detach().clone()))
    with torch.no_grad():
        full = model(tokens, use_cache=False)
        hook.remove()
        hidden = decoder.input_layernorm(model.model.embed_tokens(tokens))
        q = attn.q_proj(hidden).reshape(1, n, attn.num_heads, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(hidden).reshape(1, n, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(hidden).reshape(1, n, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        cos, sin = model.model.rotary_emb(hidden, torch.arange(n).unsqueeze(0))
        rotated_q, rotated_k = apply_rotary_pos_emb(q, k, cos, sin)
        # In head 0, coordinate 0 is also the first coordinate of the concatenation.
        library_output = float(mixed_input[0][0, -1, 0])
        one_by_one = DynamicCache()
        stream = []
        for i in range(n):
            elapsed = model(tokens[:, i:i+1], past_key_values=one_by_one, use_cache=True)
            reference = full.logits[0, i]
            incremental = elapsed.logits[0, 0]
            error = incremental - reference
            relative_l2 = float(error.norm() / reference.norm())
            assert relative_l2 < 1e-5 and incremental.argmax() == reference.argmax()
            allocated = sum(x.numel() * x.element_size()
                            for kv in zip(one_by_one.key_cache, one_by_one.value_cache) for x in kv)
            stream.append(dict(position=i, source_id=ids[i], cache_length=one_by_one.get_seq_length(),
                               cache_fp32_active_tensor_bytes=allocated,
                               full_argmax=int(reference.argmax()), cache_argmax=int(incremental.argmax()),
                               logits_max_abs_difference=float(error.abs().max()), relative_l2=relative_l2))
    query = rotated_q[0, 0, -1].double().requires_grad_()
    keys = rotated_k[0, 0].double().requires_grad_()
    values = v[0, 0, :, 0].double().requires_grad_()
    divisor = attn.head_dim ** 0.5
    scores = (keys @ query) / divisor
    probs = scores.softmax(0)
    y = probs @ values
    ds, dq, dk, dv = torch.autograd.grad(y, (scores, query, keys, values))
    with torch.no_grad():
        manual_scores = probs * (values - y)
        manual_query = keys.T @ manual_scores / divisor
        manual_keys = manual_scores[:, None] * query[None, :] / divisor
        manual_values = probs
        gradients = {"scores": (ds, manual_scores), "query": (dq, manual_query),
                     "keys": (dk, manual_keys), "value_coordinate": (dv, manual_values)}
        for actual, manual in gradients.values():
            torch.testing.assert_close(actual, manual, rtol=5e-13, atol=5e-15)
        assert abs(float(y) - library_output) < 2e-7 and abs(float(ds.sum())) < 1e-14
        funcs = {
            "s4": (lambda x: x.softmax(0) @ values, scores, (4,), float(ds[4])),
            "q0": (lambda x: ((keys @ x)/divisor).softmax(0) @ values, query, (0,), float(dq[0])),
            "k40": (lambda x: ((x @ query)/divisor).softmax(0) @ values, keys, (4, 0), float(dk[4, 0])),
        }
        differences = {}
        for name, (func, arg, index, expected) in funcs.items():
            estimates = {str(h): central_difference(func, arg, index, h) for h in (1e-4, 1e-5, 1e-6)}
            assert max(abs(result-expected) for result in estimates.values()) < 2e-9
            differences[name] = {"autograd": expected, "centered_estimates": estimates}
        return {"weights_sha256": weight_digest, "sentence_ids": ids, "layer_query_head_position_output_coordinate": [0,0,5,0],
                "model_FP32_head_output_before_wo": library_output,
                "local_FP64_output_from_real_FP32_qkv": float(y), "sqrt_head_dim": divisor,
                "scores": scores.tolist(), "probabilities": probs.tolist(), "values_coordinate_zero": values.tolist(),
                "dO0_ds": ds.tolist(), "dO0_dq0": float(dq[0]), "dO0_dk40": float(dk[4,0]),
                "dO0_dv_coordinate_zero": dv.tolist(), "dO0_ds_sum": float(ds.sum()),
                "manual_vs_autograd_max_abs": {name: float((a-b).abs().max()) for name,(a,b) in gradients.items()},
                "central_finite_difference": differences, "cache_steps": stream}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.cache), indent=2) + "\n", encoding="utf8")
