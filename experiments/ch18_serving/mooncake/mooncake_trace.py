"""Audit the three official Mooncake FAST'25 traces and optionally emit the chapter figure."""
import argparse
import hashlib
import json
import math
from itertools import groupby
from pathlib import Path

REVISION = "b1092393761008e57985660bc202ee4f01edd161"
BASE = f"https://raw.githubusercontent.com/kvcache-ai/Mooncake/{REVISION}/FAST25-release/traces/"
DIGESTS = {
    "conversation": "b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df",
    "toolagent": "48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71",
    "synthetic": "bd070915a98fc0ed264d7cfef2ce746002eb3076a695ec31ba2674c0111ec131",
}
BLOCK = 512


def quantile(sorted_lengths, probability):
    return sorted_lengths[max(0, math.ceil(probability * len(sorted_lengths)) - 1)]


def audit(name, directory):
    filename = name + "_trace.jsonl"
    data = (directory / ("moon-FAST25-release_traces_"+filename)).read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError("official trace hash differs: " + name)
    rows = [json.loads(line) for line in data.splitlines()]
    seen, hits, any_hit, last_time = set(), 0, 0, -1
    for time, group in groupby(rows, key=lambda row: row["timestamp"]):
        if time < last_time:
            raise ValueError("timestamp order changed")
        last_time = time
        pending = set()
        for row in group:
            count = row["input_length"] // BLOCK
            if len(row["hash_ids"]) < count:
                raise ValueError("trace omits a complete input block")
            ids = row["hash_ids"][:count]
            prefix = next((i for i, block in enumerate(ids) if block not in seen), len(ids))
            hits += prefix
            any_hit += int(prefix > 0)
            pending.update(ids)
        seen.update(pending)
    inputs = sorted(x["input_length"] for x in rows)
    outputs = sorted(x["output_length"] for x in rows)
    print(f"{name}: {len(rows)} requests; input/output tokens {sum(inputs)}/{sum(outputs)}")
    print(f"  input P50/P99 {quantile(inputs,.5)}/{quantile(inputs,.99)}; "
          f"output P50/P99 {quantile(outputs,.5)}/{quantile(outputs,.99)}")
    print(f"  any prior full-prefix block: {any_hit}/{len(rows)}; "
          f"previous-timestamp prefix blocks {hits}; token share {hits*BLOCK/sum(inputs):.6%}")
    return inputs, outputs


def plot(lengths, target):
    lines = [r"\begin{tikzpicture}[x=.97cm,y=3.3cm,font=\scriptsize]"]
    styles = ["teal,thick", "orange!85!black,thick,dashed", "black!80,thick,dotted"]
    for panel, title in enumerate(["输入 token 数", "输出 token 数"]):
        lines.append(r"\begin{scope}[xshift=" + str(panel*6.49) + "cm]")
        limit = 5.4 if panel == 0 else 3.45
        for y in [0,.25,.50,.75,1]:
            lines.append(r"\draw[gray!30] (0," + str(y) + ") -- (" + str(limit) + "," + str(y) + ");")
            lines.append(r"\node[left] at (0," + str(y) + ") {" + str(int(y*100)) + r"\%};")
        lines.append(r"\draw[->] (0,0) -- (" + str(limit+.1) + ",0);")
        for x in range(int(limit)+1):
            lines.append(r"\node[below] at ("+str(x)+r",0) {$10^{"+str(x)+r"}$};")
        for i, (name, arrays) in enumerate(lengths.items()):
            coords = [f"({math.log10(quantile(arrays[panel],j/100)):.4f},{j/100:.2f})" for j in range(101)]
            lines.append(r"\draw[" + styles[i]+"] plot coordinates {"+" ".join(coords)+"};")
        lines.extend([r"\node[below] at ("+str(limit/2)+",-.10) {"+title+"};",r"\end{scope}"])
    for i, label in enumerate(["对话","工具与智能体","合成负载"]):
        x = 1.1+i*3.4
        lines.append(r"\draw["+styles[i]+f"] ({x},1.12) -- ({x+.52},1.12);")
        lines.append(r"\node[right] at ("+str(x+.55)+",1.12) {"+label+"};")
    lines.append(r"\end{tikzpicture}")
    target.write_text("\n".join(lines)+"\n",encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, help="optional directory containing the three unmodified JSONL files")
    parser.add_argument("--write-tex", type=Path, help="write the two-panel percentile plot as TikZ")
    args = parser.parse_args()
    lengths = {name: audit(name, args.input_dir) for name in DIGESTS}
    if args.write_tex:
        plot(lengths,args.write_tex)


if __name__ == "__main__":
    main()
