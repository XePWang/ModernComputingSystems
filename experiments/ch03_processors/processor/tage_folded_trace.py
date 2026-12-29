"""Replay correct-path CBP branch outcomes with gem5 v24.1.0.3 TAGEBase indexing.

Each event is one dynamic control transfer, not a simulated processor cycle.
No direction predictor, target prediction or speculative front end is simulated.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from cbp_trace import BRANCH,TRACE_SHA256,records


LENGTHS=[int(5*(130/5)**(j/6)+.5) for j in range(7)]
TAG_WIDTHS=[9,9,10,10,11,11,12]


def direct_fold(history,length,width):
    bits=history & ((1<<length)-1)
    folded=0
    while bits:
        folded^=bits & ((1<<width)-1)
        bits >>= width
    return folded


def rolling_fold(fold,new,old,length,width):
    x=(fold<<1)|new
    x^=old<<(length%width)
    return (x^(x>>width))&((1<<width)-1)


def path_mix(path,bank,length):
    path &= (1<<min(16,length))-1
    def rotate9(x):
        return ((x<<bank)&511)+(x>>(9-bank))
    return rotate9((path&511)^rotate9(path>>9))


def replay(path,count):
    events=[]
    part=Counter()
    previous_expected=None
    next_pc_disagreements=0
    for insn,(pc,kind,taken,target,*_) in enumerate(records(path)):
        if previous_expected is not None and previous_expected!=pc:
            next_pc_disagreements+=1
        previous_expected=target
        part[kind]+=1
        if kind in BRANCH:
            events.append((insn,pc,kind,taken))
            if len(events)==count:
                break
    assert len(events)==count
    history=path_hist=0
    folds=[[0,0,0] for _ in LENGTHS]
    previous={}
    candidates=[]
    window=[]
    contexts=[]
    for at,(insn,pc,kind,taken) in enumerate(events):
        assert pc%4==0
        shifted=(pc>>2)&0xffffffff
        slots,tags,index_folds=[],[],[]
        for bank,(length,width,word) in enumerate(zip(LENGTHS,TAG_WIDTHS,folds),1):
            c,a,b=word
            slots.append((shifted^(shifted>>(abs(9-bank)+1))^c^path_mix(path_hist,bank,length))&511)
            tags.append((shifted^a^(b<<1))&((1<<width)-1))
            index_folds.append(c)
        snapshot={"event":at,"source_instruction":insn,"pc":hex(pc),"branch_type":kind,
                  "outcome":taken,"past16_directions":f"{history&65535:016b}",
                  "past130_directions_newest_right":f"{history:0130b}","path16":f"{path_hist:04x}",
                  "fold9":index_folds,"slot":slots,"tag":tags}
        if 128<=at<135:
            window.append(snapshot)
        if at>=130 and kind==3:
            contexts.append(snapshot)
            # Match the short history itself and its full index/tag, not just its index.
            key=(pc,history&31,slots[0],tags[0])
            for other in previous.get(key,[]):
                if taken!=other["outcome"] and slots[-1]!=other["slot"][-1] and tags[-1]!=other["tag"][-1]:
                    candidates.append((at-other["event"],other,snapshot))
            group=previous.setdefault(key,[])
            group.append(snapshot)
            if len(group)>15:
                del group[0]
        for j,(length,tag_width) in enumerate(zip(LENGTHS,TAG_WIDTHS)):
            departing=(history>>(length-1))&1
            for k,w in enumerate([9,tag_width,tag_width-1]):
                folds[j][k]=rolling_fold(folds[j][k],taken,departing,length,w)
                assert folds[j][k]==direct_fold((history<<1)|taken,length,w)
        history=((history<<1)|taken)&((1<<130)-1)
        path_hist=((path_hist<<1)|(shifted&1))&65535
    distance,a,b=min(candidates,key=lambda item:(item[0],item[1]["event"]))
    pc_rows=[s for s in contexts if s["pc"]==a["pc"]]
    return {"source_sha256":TRACE_SHA256,"source_macroinstructions_in_prefix":sum(part.values()),
            "event_count_all_control_transfers":count,"source_type_counts":dict(part),
            "consecutive_source_pc_vs_expected_mismatches_in_prefix":next_pc_disagreements,
            "L":LENGTHS,"index_bits":9,"tag_bits":TAG_WIDTHS,"path_bits":16,"inst_shift":2,
            "verified_updates":count*len(LENGTHS)*3,"consecutive_events":window,
            "same_pc_opposite_results":{"rule":"closest pair after warmup with identical L=5 history, index and tag, differing L=130 index AND tag; earliest tie, search last 15 occurrences per short key",
                "event_distance":distance,"a":a,"b":b,"observed_warmed_conditionals_at_pc":len(pc_rows),
                "taken_at_pc":sum(s["outcome"] for s in pc_rows),
                "distinct_index_tag_at_each_bank":[len(set((s["slot"][j],s["tag"][j]) for s in pc_rows)) for j in range(7)]}}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace",type=Path)
    ap.add_argument("--events",type=int,default=4096)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    a.output.write_text(json.dumps(replay(a.trace,a.events),indent=2)+"\n",encoding="utf8")
