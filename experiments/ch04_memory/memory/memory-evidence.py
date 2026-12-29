"""Reproduce the double-word cache projections and host distances in chapter 04.

Give the pinned Octopus six-island CSV as the sole argument. The device graph
is projected onto hosts for the hop count. Neither calculation is a timing run.
"""
import argparse
from collections import Counter, defaultdict, deque
import csv
from hashlib import sha256
from io import StringIO
from itertools import combinations
from pathlib import Path


def word_positions(order, block=56):
    return Counter((row * order + column) % 8192
                   for row in range(block) for column in range(block))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Octopus octopus_6island_96server.csv, commit a27416f")
    raw = parser.parse_args().csv.read_bytes()
    if sha256(raw).hexdigest() != "9cb42dc1cb7d121f075e0db4a460d1f70ec57b8e95f74f188571dd9d3fda160d":
        raise ValueError("Expected the original pinned CSV bytes.")
    devices = defaultdict(set)
    for entry in csv.DictReader(StringIO(raw.decode("ascii"))):
        devices[int(entry["pool"])].add(int(entry["server"]))
    overlaps = Counter(pair for members in devices.values() for pair in combinations(sorted(members), 2))
    assert sum(overlaps.values()) == 1152 and Counter(overlaps.values()) == {1:1124, 2:14}
    neighbors = defaultdict(set)
    for first, second in overlaps:
        neighbors[first].add(second)
        neighbors[second].add(first)
    distance_histogram = Counter()
    for source in sorted(neighbors):
        distances = {source: 0}
        queue = deque([source])
        while queue:
            current = queue.popleft()
            for neighbor in neighbors[current]:
                if neighbor not in distances:
                    distances[neighbor] = distances[current] + 1
                    queue.append(neighbor)
        assert len(distances) == len(neighbors)
        distance_histogram.update(distance for node, distance in distances.items() if node > source)
    assert distance_histogram == {1:1138, 2:3413, 3:9}
    print("Host-pair distances in shared-device transfers:", sorted(distance_histogram.items()))
    witness = [(20, 123, 6), (6, 12, 0), (0, 157, 88)]
    assert all({u, v} <= devices[pool] for u, pool, v in witness)
    assert 88 not in neighbors[20] and not (neighbors[20] & neighbors[88])
    print("Shortest witness from host 20 to 88 (host, device, host):", witness)
    for order, expected in [(293, 1904), (295, 3136), (300, 3136)]:
        occupancy = word_positions(order)
        assert len(occupancy) == expected
        print(f"Order {order}: {sum(occupancy.values())} words, {len(occupancy)} positions")

if __name__ == "__main__":
    main()

