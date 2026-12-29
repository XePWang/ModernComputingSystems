"""Replay the CBP integer sample's real effective addresses in paired LRU caches.

Same 32 KiB capacity and 32-byte lines. Only associativity changes. Both streams
are issued in trace order with write allocation and start empty. This is a model
over effective addresses, not a measurement of the traced core or an R10000.
"""

from pathlib import Path as _Path
_src = _Path(__file__).resolve().parent
_exp = _src.parents[1]

import argparse
from collections import Counter, OrderedDict
import json
from pathlib import Path

import sys
sys.path.insert(0, str((_exp / "ch03_processors/processor")))
from cbp_trace import TRACE_SHA256,records


def resident(cache,line,ways):
    if line in cache:
        cache.move_to_end(line)
        return True
    cache[line]=None
    if len(cache)>ways:
        cache.popitem(last=False)
    return False


def reuse_distances(sequence):
    """Count different lines newer than the previous access to this line."""
    tree=[0]*(len(sequence)+1)
    last={}

    def update(pos,delta):
        while pos<len(tree):
            tree[pos]+=delta
            pos+=pos & -pos

    for pos,line in enumerate(sequence,1):
        prior=last.get(line)
        if prior is None:
            distance=None
        else:
            older=0
            cursor=prior
            while cursor:
                older+=tree[cursor]
                cursor-=cursor & -cursor
            distance=len(last)-older
            update(prior,-1)
        update(pos,1)
        last[line]=pos
        yield distance


def replay(path):
    line_bytes,sets,ways=32,512,2
    two=[OrderedDict() for _ in range(sets)]
    full=OrderedDict()
    last={}
    events=[]
    outcomes=[]
    tally=Counter()
    geometry=Counter()
    first={}
    samples=[]
    for ip,(pc,kind,_,__,addr,size) in enumerate(records(path)):
        if addr is None:
            continue
        geometry["load" if kind==1 else "store"]+=1
        assert size>0
        low=addr//line_bytes
        high=(addr+size-1)//line_bytes
        geometry["straddle_line"]+=int(high>low)
        for line in range(low,high+1):
            n=len(events)
            blockset=line%sets
            cold=line not in last
            ht=resident(two[blockset],line,ways)
            hf=resident(full,line,sets*ways)
            label=f"2way_{'hit' if ht else 'miss'}_full_{'hit' if hf else 'miss'}"
            tally[label]+=1
            if not cold and ht!=hf and label not in first:
                prior=last[line]
                intervening=events[prior+1:n]
                unique={elem[2] for elem in intervening}
                same=[(prior+idx+1,*v) for idx,v in enumerate(intervening) if v[2]%sets==blockset]
                first_each={}
                for item in same:
                    first_each.setdefault(item[3],item)
                if (ht and len(unique)>=sets*ways and len(first_each)<ways) or (
                        hf and len(unique)<sets*ways and len(first_each)>=ways):
                    watch={prior,n,*[v[0] for v in first_each.values()]}
                    witness_set=OrderedDict()
                    steps=[]
                    for index,(_,_,line_id) in enumerate([*events,(ip,pc,line)]):
                        if line_id%sets==blockset:
                            before=tuple(witness_set)
                            hit=resident(witness_set,line_id,ways)
                            if index in watch or (index>prior and before!=tuple(witness_set)):
                                steps.append({"reference":index,"line":hex(line_id*line_bytes),"hit":hit,
                                              "resident_lru_to_mru":[hex(x*line_bytes) for x in witness_set]})
                    first[label]={"line_address":hex(line*line_bytes),"set":blockset,
                                  "begin_ref":prior,"end_ref":n, "begin_pc":hex(events[prior][1]),"end_pc":hex(pc),
                                  "begin_macro_instruction":events[prior][0],"end_macro_instruction":ip,
                                  "distinct_intervening_lines_all":len(unique),"distinct_intervening_in_set":len(first_each),
                                  "set_state_after_reference":steps,
                                  "first_access_to_each_conflicting_line":[{"reference":r,"source_instruction":i,"pc":hex(p),"line_address":hex(l*line_bytes)}
                                      for r,i,p,l in first_each.values()]}
            last[line]=n
            events.append((ip,pc,line))
            outcomes.append((ht,hf))
            if (n+1)%10000==0:
                samples.append({"references":n+1,"two_miss":tally["2way_miss_full_hit"]+tally["2way_miss_full_miss"],
                                "full_miss":tally["2way_hit_full_miss"]+tally["2way_miss_full_miss"]})
    assert sum(tally.values())==len(events)
    lines=[event[2] for event in events]
    per_set=[[] for _ in range(sets)]
    for n,line in enumerate(lines):
        per_set[line%sets].append(n)
    max_global=max_set=0
    for n,distance in enumerate(reuse_distances(lines)):
        assert outcomes[n][1]==(distance is not None and distance<sets*ways)
        if distance is not None:
            max_global=max(max_global,distance)
    for occurrences in per_set:
        for n,distance in zip(occurrences,reuse_distances([lines[i] for i in occurrences])):
            assert outcomes[n][0]==(distance is not None and distance<ways)
            if distance is not None:
                max_set=max(max_set,distance)
    return {"source_sha256":TRACE_SHA256,"line_bytes":line_bytes,"capacity_bytes":line_bytes*sets*ways,
            "source_macroinstructions":ip+1,"memory_operands":dict(geometry),"line_references":len(events),
            "cold_lines":len(last),"two_by_two_contingency":dict(tally),"witnesses":first,"cumulative_every_10000":samples,
            "independently_checked_hit_flags":2*len(lines),"max_finite_global_reuse_distance":max_global,
            "max_finite_per_set_reuse_distance":max_set}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace",type=Path)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    a.output.write_text(json.dumps(replay(a.trace),indent=2)+"\n",encoding="utf8")
