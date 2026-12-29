"""Enumerate the two-thread store-buffering example in chapter 4 (Python 3)."""

from collections import deque
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class State:
    pc: tuple = (0, 0)
    memory: tuple = (0, 0)
    pending: tuple = (False, False)
    reads: tuple = (None, None)


def updated(pair, index, value):
    return (value, pair[1]) if index == 0 else (pair[0], value)


def transitions(state, buffered, fenced):
    """Each actor stores to its own word, then reads the other actor's word."""
    fence_mask = (fenced, fenced) if isinstance(fenced, bool) else fenced
    for core in range(2):
        last_pc = 3 if fence_mask[core] else 2
        pc = state.pc[core]
        own, other = "xy"[core], "yx"[core]
        advance = updated(state.pc, core, pc + 1)
        if pc == 0:
            if buffered:
                yield f"P{core}: issue W({own},1)", replace(
                    state, pc=advance, pending=updated(state.pending, core, True)
                )
            else:
                yield f"P{core}: W({own},1)", replace(
                    state, pc=advance, memory=updated(state.memory, core, 1)
                )
        elif fence_mask[core] and pc == 1:
            if not state.pending[core]:
                yield f"P{core}: fence", replace(state, pc=advance)
        elif pc == last_pc - 1:
            value = state.memory[1 - core]
            yield f"P{core}: R({other})={value}", replace(
                state, pc=advance, reads=updated(state.reads, core, value)
            )
        if state.pending[core]:
            yield f"P{core}: drain {own}", replace(
                state,
                pending=updated(state.pending, core, False),
                memory=updated(state.memory, core, 1),
            )


def enumerate_outcomes(buffered=False, fenced=False):
    initial = State()
    queue = deque([(initial, ())])
    visited = {initial}
    outcomes = {}
    while queue:
        state, trace = queue.popleft()
        if None not in state.reads and not any(state.pending):
            outcomes.setdefault(state.reads, trace)
        for action, after in transitions(state, buffered, fenced):
            if after not in visited:
                visited.add(after)
                queue.append((after, trace + (action,)))
    return outcomes


if __name__ == "__main__":
    sequential = {(0, 1), (1, 0), (1, 1)}
    for name, buffered, fenced, expected in (
        ("SC", False, False, sequential),
        ("write buffer", True, False, sequential | {(0, 0)}),
        ("write buffer + fence on core 0", True, (True, False), sequential | {(0, 0)}),
        ("write buffer + fence on core 1", True, (False, True), sequential | {(0, 0)}),
        ("write buffer + full fence on both cores", True, True, sequential),
    ):
        traces = enumerate_outcomes(buffered, fenced)
        if set(traces) != expected:
            raise AssertionError((name, sorted(traces)))
        print(f"{name}: {sorted(traces)}")
        if (0, 0) in traces:
            print("  witness:", " -> ".join(traces[(0, 0)]))
