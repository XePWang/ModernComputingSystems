"""Draw the host-pair overlap of the published Octopus-96 graph.

Run with Python and PyMuPDF. Supply the pinned CSV as an argument
for an offline build. Output is placed below .work/experiments/.
"""

from pathlib import Path as _Path
_src = _Path(__file__).resolve().parent
_exp = _src.parents[1]
_book = _exp.parent
_out = _book / ".work/experiments" / _src.relative_to(_exp) / _Path(__file__).stem
_out.mkdir(parents=True, exist_ok=True)

import csv
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
from pathlib import Path
import sys

import pymupdf

commit = "a27416fbaacad82c084951d9d026a47f38cda46d"
url = f"https://raw.githubusercontent.com/yuhong-zhong/Octopus-CXL-Pod/{commit}/mpd_topo/octopus_6island_96server.csv"
data = Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(data).hexdigest() == "9cb42dc1cb7d121f075e0db4a460d1f70ec57b8e95f74f188571dd9d3fda160d"
hosts, pools = defaultdict(set), defaultdict(set)
for row in csv.DictReader(data.decode().splitlines()):
    host, pool = int(row["server"]), int(row["pool"])
    hosts[host].add(pool)
    pools[pool].add(host)
assert set(hosts) == set(range(96)) and set(pools) == set(range(192))
assert set(map(len, hosts.values())) == {8} and set(map(len, pools.values())) == {4}
for host in hosts:
    internal = {pool for pool in hosts[host] if pool < 120}
    assert len(internal) == 5 and all(pool // 20 == host // 16 for pool in internal)

within, between = Counter(), Counter()
internal_overlap = Counter()
document = pymupdf.open()
page = document.new_page(width=310, height=224)
page.insert_font(fontname="AuditRegular", fontbuffer=pymupdf.Font("helv").buffer)
page.insert_font(fontname="AuditBold", fontbuffer=pymupdf.Font("hebo").buffer)
left, top, cell = 26, 15, 1.95
colors = [(0.94, 0.95, 0.95), (0.13, 0.42, 0.45), (0.76, 0.34, 0.13)]
shapes = [page.new_shape() for color in colors]
for first, second in combinations(sorted(hosts), 2):
    count = len(hosts[first] & hosts[second])
    stats = within if first // 16 == second // 16 else between
    if stats is within:
        shared_internal = {pool for pool in hosts[first] & hosts[second] if pool < 120}
        internal_overlap[len(shared_internal)] += 1
    stats[count] += 1
    for x, y in [(first, second), (second, first)]:
        pos_x, pos_y = left+x*cell, top+y*cell
        shapes[count].draw_rect(pymupdf.Rect(pos_x, pos_y, pos_x+cell, pos_y+cell))
for shape, color in zip(shapes, colors):
    shape.finish(color=None, fill=color)
    shape.commit()
for i in range(7):
    x, y = left+16*i*cell, top+16*i*cell
    page.draw_line((x, top), (x, top+96*cell), color=(.43,.49,.51), width=.34)
    page.draw_line((left, y), (left+96*cell, y), color=(.43,.49,.51), width=.34)
    if i < 6:
        page.insert_text((x, top+96*cell+10), str(i*16), fontsize=7, fontname="AuditRegular")
        page.insert_text((5, y+7), str(i*16), fontsize=7, fontname="AuditRegular")
page.insert_text((left, 10), "Host ID", fontsize=8, fontname="AuditBold")
page.insert_text((left+96*cell-13, top+96*cell+18), "Host ID", fontsize=8, fontname="AuditBold")
page.insert_text((223, 42), "Shared MPDs", fontsize=9, fontname="AuditBold")
for n,color in enumerate(colors):
    y=50+15*n
    page.draw_rect((223,y,232,y+9),color=(.45,.5,.5),fill=color,width=.3)
    page.insert_text((238,y+8),str(n),fontsize=8,fontname="AuditRegular")
page.insert_text((223,123), "S2 and S28", fontsize=9, fontname="AuditBold")
page.insert_text((223,138), "P120, P154", fontsize=8, fontname="AuditRegular")
page.insert_text((223,171), "96 hosts", fontsize=8, fontname="AuditRegular")
page.insert_text((223,183), "192 MPDs", fontsize=8, fontname="AuditRegular")
page.insert_text((223,195), "768 links", fontsize=8, fontname="AuditRegular")
assert (within, between)==(Counter({1:718,2:2}),Counter({0:3422,1:406,2:12}))
assert internal_overlap == Counter({1: 720})
assert hosts[64] & hosts[76] == {96, 190}
assert hosts[89] & hosts[91] == {102, 191}
assert hosts[2] & hosts[28] == {120,154}
document.save(_out/"cxl-octopus-overlap.pdf", garbage=4, deflate=True)
print("Within:", dict(within), "Between:", dict(between))
print("Within, island-specific MPDs only:", dict(internal_overlap))
