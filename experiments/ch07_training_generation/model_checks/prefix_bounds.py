"""Bound consecutive acceptance from a partial conditional overlap table."""
from pathlib import Path
import json
import math


EXP = Path(__file__).resolve().parents[2]

def read(name):
    return json.loads((EXP / name).read_text(encoding="utf-8-sig"))


data = read('ch07_training_generation/training/conditional-acceptance.json')
alpha = data['first_acceptance']
rows = data['examined']
assert len({r['id'] for r in rows}) == len(rows)
assert all(0 <= r['next_overlap'] <= 1 and r['first_mass'] >= 0 for r in rows)
assert math.fsum(r['first_mass'] for r in rows) <= alpha <= 1

def reduction(r):
    return r['first_mass'] * (1 - r['next_overlap'])

def scan(order, label):
    low, high = 0., alpha
    found = False
    for i, r in enumerate(order, 1):
        before = high
        low += r['first_mass'] * r['next_overlap']
        high -= reduction(r)
        if high < alpha ** 2 and not found:
            print(f"{label}: n={i} token={r['id']} upper={before:.9f}->{high:.9f} lower={low:.9f}")
            found = True
        if i in (40, len(order)):
            print(f"  n={i} joint=[{low:.9f},{high:.9f}] conditional=[{low/alpha:.9f},{high/alpha:.9f}]")
    assert found

print(f'alpha={alpha:.9f} alpha^2={alpha**2:.9f}')
scan(rows, 'first mass')
scan(sorted(rows, key=reduction, reverse=True), 'offline reduction')
