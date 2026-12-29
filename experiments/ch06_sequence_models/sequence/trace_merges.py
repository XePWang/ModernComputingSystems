"""Replay an ASCII word with its preceding space using SmolLM2's published BPE ranks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def merge_word(model, initial):
    ranks = {tuple(pair.split() if isinstance(pair, str) else pair): rank
             for rank, pair in enumerate(model["merges"])}
    symbols = list(initial)
    trace = []
    while len(symbols) > 1:
        pairs = zip(symbols, symbols[1:])
        candidates = [(ranks[pair], pair) for pair in pairs if pair in ranks]
        if not candidates:
            break
        rank, best = min(candidates)
        updated = []
        index = 0
        while index < len(symbols):
            if tuple(symbols[index:index + 2]) == best:
                updated.append("".join(best))
                index += 2
            else:
                updated.append(symbols[index])
                index += 1
        symbols = updated
        trace.append(dict(rank=rank, pair=best, result=symbols))
    return dict(initial=initial, steps=trace, ids=[model["vocab"][s] for s in symbols])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    data = args.tokenizer.read_bytes()
    assert sha256(data).hexdigest() == "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
    result = merge_word(json.loads(data)["model"], "\u0120sentence")
    assert result["ids"] == [6330]
    print(json.dumps(result, ensure_ascii=True, indent=2))
