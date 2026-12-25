#!/usr/bin/env python3
"""Verify a LogicPot solution file against instance.json.
Solution format: first line score, second line 700 group ids (0-9).
Usage: verify.py [solution.txt ...]  (default: results/best_*.txt)
"""
import glob, json, sys, collections

inst = json.load(open("logicpot/instance.json"))
edges = inst["quarrels"]
cap = inst["per_round"]

def check(path):
    toks = open(path).read().split()
    claimed = int(toks[0]); sol = [int(x) for x in toks[1:]]
    assert len(sol) == inst["ringers"], f"{path}: {len(sol)} ids"
    sizes = collections.Counter(sol)
    assert max(sizes.values()) <= cap, f"{path}: group over cap {sizes}"
    score = sum(w for u, v, w in edges if sol[u] == sol[v])
    print(f"{path}: claimed={claimed} recomputed={score} sizes={sorted(sizes.values())}")
    assert score == claimed, f"{path}: score mismatch"
    return score

paths = sys.argv[1:] or sorted(glob.glob("results/best_*.txt"))
assert paths, "no solution files"
best = min(check(p) for p in paths)
print(f"BEST {best}")
