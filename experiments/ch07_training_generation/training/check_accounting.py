"""Recalculate numerical formats, the ZeRO paper's 7.5B example, and published LoRA ranks."""
import argparse
import json
import math
from pathlib import Path


def decode(e, m, bias, *, finite=False):
    values=[]
    for exponent in range(2**e):
        for fraction in range(2**m):
            if exponent==2**e-1 and (not finite or fraction==2**m-1):
                continue
            s = math.ldexp(fraction/2**m,1-bias) if exponent==0 else math.ldexp(1+fraction/2**m,exponent-bias)
            values.append(s)
    return values


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    data={}
    for name,e,m,bias,finite in [("fp16",5,10,15,False),("bf16",8,7,127,False),
                                ("e4m3fn",4,3,7,True),("e5m2",5,2,15,False)]:
        values=decode(e,m,bias,finite=finite)
        data[name]={"min_subnormal":min(v for v in values if v>0),
                    "min_normal":2**(1-bias),"max_finite":max(values),
                    "spacing_above_one":min(v-1 for v in values if v>1)}
    # OCP E2M1 uses all exponents and fractions (no all-ones reservation).
    levels=[0,.5]+[math.ldexp(1+f/2,e-1) for e in (1,2,3) for f in (0,1)]
    data["mx_fp4"]={"positive_and_zero_levels":levels,"payload_b":32*4,
                    "shared_exponent_b":8,"effective_bits_per_scalar":(32*4+8)/32}
    n,dp=7_500_000_000,64
    data["ZeRO_per_rank_decimal_GB"]={"parameters":n,"data_parallel":dp,
         "baseline":16*n/1e9,"stage1":(4+12/dp)*n/1e9,"stage2":(2+14/dp)*n/1e9,
         "stage3":16*n/dp/1e9}
    # GPT-3 175B uses 96 layers and width 12,288. Adapt q and v in every layer.
    data["LoRA_query_value_175B"]={str(r):2*96*r*(12288+12288) for r in [1,8]}
    # A hypothetical scaling-law comparison only in the accounting conventions of its paper.
    data["chinchilla_published_sizes"]={"gopher_tokens_per_parameter":300/280,
             "chinchilla_tokens_per_parameter":1400/70,"tokens_ratio":1400/300,
             "parameter_ratio":280/70}
    # Two draft draws with replacement rejected or accepted according to the same context
    # are not a sequence-level i.i.d. assumption; these numbers use the paper's stylized
    # constant-alpha, constant-c model, not measured serving latency.
    alpha,gamma,c=.8,2,.0
    data["spec_expected_outputs_table1"] = {"alpha":alpha,"gamma":gamma,
          "expected_committed":sum(alpha**i for i in range(gamma+1))}
    args.output.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
