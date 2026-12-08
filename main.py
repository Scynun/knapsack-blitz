#!/usr/bin/env python3
"""Exact 0/1 knapsack solver for make.fun bounty
u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.

Reads the batch from /input/<id>.in, writes answers to /output/<id>.out.
Standard input is closed and standard output is not read.
Python 3.13, standard library only.

Method picker (per case, cheapest first):
  - all usable items fit -> sum of values
  - DP over capacities (n*W small)
  - DP over values (n*sumV small)
  - meet in the middle (n <= 34)
  - Pareto-frontier fallback (exact, only if no bound applies)

Note: single-item "dominance" pruning is NOT valid for 0/1 knapsack
(a dominated item can still belong to the optimum together with its
dominator, e.g. (4,40)+(6,30) at W=10), so no item is ever dropped
except value-0 items and items heavier than W, both provably useless.
"""

import bisect
import os

INF = float("inf")


def dp_capacity(items, W):
    """0/1 knapsack DP over capacities. dp[j] = max value with weight <= j.

    Inner loop is C-level: map(max, ...) over slices.
    """
    dp = [0] * (W + 1)
    for w, v in items:
        # dp[j] = max(dp[j], dp[j - w] + v) for j >= w.
        # RHS is fully materialised before the assignment happens.
        dp[w:] = list(map(max, dp[w:], map(v.__add__, dp)))
    return dp[W]


def dp_value(items, W, sum_v):
    """0/1 knapsack DP over values. dp[x] = min weight achieving value x."""
    big = 10 ** 30
    dp = [big] * (sum_v + 1)
    dp[0] = 0
    for w, v in items:
        # dp[x] = min(dp[x], dp[x - v] + w) for x >= v.
        dp[v:] = list(map(min, dp[v:], map(w.__add__, dp)))
    for x in range(sum_v, -1, -1):
        if dp[x] <= W:
            return x
    return 0


def _subsets(part):
    sums = [(0, 0)]
    for w, v in part:
        sums += [(sw + w, sv + v) for sw, sv in sums]
    return sums


def meet_in_middle(items, W):
    """Exact meet in the middle. items already filtered to weight <= W."""
    n = len(items)
    half = n // 2
    left = _subsets(items[:half])
    right = _subsets(items[half:])
    # Prune right half to its Pareto frontier: increasing weight, and
    # strictly increasing best value so far.
    right.sort(key=lambda p: (p[0], -p[1]))
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if w > W:
            continue
        if v > best:
            best = v
            rw.append(w)
            rv.append(v)
    ans = 0
    br = bisect.bisect_right
    for w, v in left:
        if w > W:
            continue
        i = br(rw, W - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > ans:
                ans = tot
    return ans


def pareto_frontier(items, W):
    """Exact fallback: maintain the nondominated (weight, value) frontier."""
    frontier = [(0, 0)]  # sorted by weight, values strictly increasing
    for w, v in items:
        # candidates: frontier shifted by (w, v), merged, then re-pruned
        cand = [(fw + w, fv + v) for fw, fv in frontier if fw + w <= W]
        merged = sorted(frontier + cand)
        new = []
        best = -1
        for fw, fv in merged:
            if fv > best:
                best = fv
                new.append((fw, fv))
        frontier = new
    return frontier[-1][1] if frontier else 0


def solve_case(items, W):
    """items: list of (weight, value) as read. Returns max total value."""
    if W <= 0 or not items:
        return 0
    usable = [(w, v) for (w, v) in items if w <= W and v > 0]
    if not usable:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v

    n = len(usable)
    sum_v = total_v

    cost_w = n * W if n * W <= 2_000_000 else INF
    cost_v = n * sum_v if n * sum_v <= 2_000_000 else INF
    if n <= 34:
        cost_m = (1 << (n // 2)) + (1 << (n - n // 2))
    else:
        cost_m = INF

    # NB: when every cost is INF the comparisons below would all be True,
    # so pick by explicit minimum and fall back when nothing is finite.
    best = min(cost_w, cost_v, cost_m)
    if best == INF:
        return pareto_frontier(usable, W)
    if cost_w == best:
        return dp_capacity(usable, W)
    if cost_v == best:
        return dp_value(usable, W, sum_v)
    return meet_in_middle(usable, W)


def main():
    # The sandbox exposes the mount points as MAKEFUN_INPUT_DIR /
    # MAKEFUN_OUTPUT_DIR (process driver) and as /input / /output
    # (container mounts). Defaults cover the container case.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    if not names:
        return
    in_path = os.path.join(in_dir, names[0])
    stem = names[0][:-3]
    with open(in_path, "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    if not nums:
        answers = []
    else:
        t = nums[0]
        pos = 1
        answers = []
        for _ in range(t):
            if pos + 1 >= len(nums):
                break
            n = nums[pos]
            W = nums[pos + 1]
            pos += 2
            items = []
            for _ in range(n):
                items.append((nums[pos], nums[pos + 1]))
                pos += 2
            answers.append(solve_case(items, W))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, stem + ".out")
    with open(out_path, "w") as f:
        f.write("\n".join(map(str, answers)))
        if answers:
            f.write("\n")


if __name__ == "__main__":
    main()
