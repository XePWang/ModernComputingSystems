"""Enumerate contiguous three-reader decompositions of the saved ResNet head."""
import json
from itertools import combinations
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]

DATA = EXP / 'ch15_recovery/recovery'


obs = json.loads((DATA / 'reshard-observed.json').read_text(encoding='utf8'))
# Use recorded container sizes. The model checkpoint itself is not distributed.
files = obs['files']
assert obs['torch'] == '2.5.1+cpu'
readers = obs['readers']
segments = {}
for reader in readers:
    for item in reader['items']:
        name = item['file']
        key = name, item['tensor']
        start = item['source_chunk'][0]
        stop = start + item['source_offset'][0] + item['extents'][0]
        segments[key] = start, max(segments.get(key, (0, 0))[1], stop)

intervals = sorted(span for (f, t), span in segments.items() if t == 'fc.weight')
assert intervals == [(i, i + 250) for i in range(0, 1000, 250)]
assert len(segments) == 8
assert all(segments[f, 'fc.bias'] == segments[f, 'fc.weight'] for f, _ in segments)
sizes = {files[f] for f, t in segments}
assert sizes == {515320}
size = sizes.pop()
cuts = {a for a, _ in intervals[1:]}
n = intervals[-1][1]
front = {}
for i, j in combinations(range(1, n), 2):
    rows = i, j - i, n - j
    # Starting from four old intervals, only a genuinely new cut adds a piece.
    reads = 4 + (i not in cuts) + (j not in cuts)
    point = max(rows), rows
    if reads not in front or point < front[reads]:
        front[reads] = point

def intersections(rows):
    edges = [0, rows[0], n - rows[2], n]
    return [[max(0, min(b, d) - max(a, c)) for a, b in intervals]
            for c, d in zip(edges, edges[1:])]

actual = tuple(r['rows'][1] - r['rows'][0] for r in readers)
assert actual == (334, 333, 333)
for reader, row in zip(readers, intersections(actual), strict=True):
    for tensor in ('fc.weight', 'fc.bias'):
        spans = {i['source_chunk'][0]: i['extents'][0] for i in reader['items'] if i['tensor'] == tensor}
        assert [spans.get(a, 0) for a, b in intervals] == row
assert sum(x > 0 for row in intersections(actual) for x in row) * size == obs['totals']['requested_container_bytes']
returned = sum(m['returned'] for r in readers for m in r['stream_reads'].values())
assert returned == obs['totals']['file_api_data_bytes_returned'] + 3*files['.metadata']
assert {k: v[0] for k, v in front.items()} == {4: 500, 5: 375, 6: 334}
print('max_rows file_pairs container_bytes row_counts overlap_matrix')
for k, (peak, rows) in sorted(front.items(), reverse=True):
    matrix = intersections(rows)
    assert sum(x > 0 for row in matrix for x in row) == k
    print(peak, k, k * size, rows, matrix)
print('observed', actual, intersections(actual), 'including_stream_and_index', returned)
