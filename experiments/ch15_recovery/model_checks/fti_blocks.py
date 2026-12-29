"""Count recoverable host subsets for the configuration in FTI, SC '11, Fig. 1."""
from collections import Counter
from itertools import combinations
from math import comb

# Each surviving host supplies two fragments per group. Four fragments suffice.
hosts = frozenset(range(1, 9))
groups = (frozenset(range(1, 5)),) * 3 + (frozenset(range(5, 9)),) * 3


def unreadable_groups(online):
    return sum(len(g & online) < 2 for g in groups)


if __name__ == "__main__":
    total = 0
    print("online recoverable subsets")
    for k in range(9):
        cases = list(combinations(hosts, k))
        good = sum(unreadable_groups(set(s)) == 0 for s in cases)
        check = sum(comb(4, j) * comb(4, k - j) for j in range(2, 5) if 2 <= k - j <= 4)
        assert good == check
        total += good
        print(k, good, len(cases))
    counts = Counter(unreadable_groups(hosts - set(s)) for s in combinations(hosts, 3))
    assert total == 121 and counts == {0: 48, 3: 8}
    print("recoverable", total, "of", 2 ** len(hosts))
    print("three failed hosts: (unreadable groups, subsets)", sorted(counts.items()))
