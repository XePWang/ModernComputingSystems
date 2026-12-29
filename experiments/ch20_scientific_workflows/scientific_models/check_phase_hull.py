"""Extract the published Cu-Zn sub-system and validate binary decomposition energies by exact stoichiometry."""
import argparse
import csv
import hashlib
import itertools
import json
import re
from fractions import Fraction
from pathlib import Path

ROOT="https://storage.googleapis.com/gdm_materials_discovery/"
TABLES={
    "stable":("gnome_data/stable_materials_summary.csv","1733766213874196","c37bffb9dd6c51d38d259a2d340ecf796194729f656d474828512390db1ff0c9"),
    "external":("external_data/external_materials_summary.csv","1725385572723387","69e196a0b91acecad3e72bef1d2959e8897fb21ef526fa7891ce494ac7499e80"),
    "mp":("external_data/mp_snapshot_summary.csv","1725385573052977","ef49401c04c05227e1da5397bb0c3e91f71a9469dc192119f0aff42e73a2835f"),
}

def reduced_rows(cache):
    extracted=[]
    for source,(obj,version,digest) in TABLES.items():
        target=cache/(source+".csv")
        with target.open("rb") as fh:
            assert hashlib.file_digest(fh,"sha256").hexdigest()==digest
        with target.open(encoding="utf-8",newline="") as fh:
            for row in csv.DictReader(fh):
                form=row["Composition"]
                parts=re.findall(r"([A-Z][a-z]*)(\d+)",form)
                if not parts or set(el for el,k in parts)-{"Cu","Zn"}:
                    continue
                assert "".join(e+n for e,n in parts)==form
                n=dict((el,int(k)) for el,k in parts)
                assert sum(n.values())==float(row["NSites"])
                extracted.append(dict(dataset=source,formula=form,id=row["MaterialId"],
                    cu=n.get("Cu",0),zn=n.get("Zn",0),Etot_eV=row["Corrected Energy"],
                    official_e_above_all_eV_per_atom=row["Decomposition Energy Per Atom All"]))
    return extracted


def composition(row):
    return Fraction(row["zn"],row["cu"]+row["zn"])


def energy(row):
    return Fraction(row["Etot_eV"])/(row["cu"]+row["zn"])


def decompose(target,pool):
    """Linear program with two equalities; an extreme point activates at most two phases."""
    x=composition(target)
    candidates=[]
    for row in pool:
        if composition(row)==x:
            candidates.append((energy(row),[(row["id"],Fraction(1))]))
    for left,right in itertools.combinations(sorted(pool,key=composition),2):
        a,b=composition(left),composition(right)
        if a<x<b:
            w=(x-a)/(b-a)
            assert (1-w)*a+w*b==x
            candidates.append(((1-w)*energy(left)+w*energy(right),
                               [(left["id"],1-w),(right["id"],w)]))
    E,components=min(candidates,key=lambda v:v[0])
    return dict(candidate_eV_per_atom=float(energy(target)),hull_eV_per_atom=float(E),
                signed_meV_per_atom=float(1000*(energy(target)-E)),
                atom_fractions={ident:str(w) for ident,w in components})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    entries=reduced_rows(a.tables)
    pool=[r for r in entries if r["dataset"]!="mp"]
    known=next(r for r in entries if r["id"]=="mp-987")
    new=next(r for r in pool if r["id"]=="f191786b7f")
    result=dict(metal_system=["Cu","Zn"],input_tables={k:{"object":n,"generation":v,"sha256":h} for k,(n,v,h) in TABLES.items()},
                entries_by_source={name:sum(r["dataset"]==name for r in entries) for name in TABLES},
                CuZn_MP_against_updated_hull=decompose(known,pool),
                Cu11Zn15_against_updated_hull=decompose(new,pool),
                Cu11Zn15_leave_one_out=decompose(new,[r for r in pool if r["id"]!=new["id"]]))
    a.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
