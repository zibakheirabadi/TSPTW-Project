"""
phase2.py - Phase 2 (Mandatory - 30 Points): Constraint Satisfaction (CSP) Search
=================================================================================
Objective:
    Overcome the Greedy Trap by formulating tour construction as a Constraint
    Satisfaction Problem (CSP) using:
      1. Chronological Backtracking Search
      2. Forward Checking (1-step look-ahead pruning)
      3. MRV / Minimum Slack variable/value ordering heuristic

Acceptance Criteria:
    - Outperform Phase 1 Greedy-C on both datasets.
    - Failure Rate < 15% on `050_medium` and < 50% on `050_hard` within the fixed CPU time limit.
"""

import time
import argparse
from typing import List, Set
from utils import (
    TSPTWInstance,
    load_dataset,
    evaluate_solver_on_dataset,
    DEFAULT_TIME_LIMIT,
)


def forward_check(
    instance: TSPTWInstance,
    current_node: int,
    current_time: float,
    unvisited: Set[int],
) -> bool:
    """
    Forward Checking (Look-Ahead Pruning):
    Verifies that from `current_node` at `current_time`, EVERY remaining unvisited
    customer k can still be reached directly before its deadline u_k:
        current_time + d(current_node, k) <= u_k

    If even a single unvisited customer k violates this condition, no valid completion
    of the current partial path can ever exist, so this branch MUST be pruned immediately.

    Args:
        instance: TSPTWInstance object.
        current_node: Last visited node ID.
        current_time: Service start time at `current_node`.
        unvisited: Set of unvisited customer node IDs.

    Returns:
        True if all unvisited customers remain directly reachable; False if a dead-end is detected.
    """
    # =========================================================================
    # TODO [Phase 2 - Part A]: Implement Forward Checking.
    # Tip: Also check whether returning to depot (0) after visiting any single
    #      remaining node k is feasible: max(l_k, current_time + d(curr, k)) + d(k, 0) <= u_0.
    # =========================================================================
    dist = instance.dist_matrix
    windows = instance.time_windows
    l_0, u_0 = windows[0]

    for k in unvisited:
        arrival = current_time + dist[current_node][k]
        l_k, u_k = windows[k]

        # شرط اول: مشتری k باید مستقیماً قابل‌دسترس باشد
        if arrival > u_k + 1e-9:
            return False

        # شرط دوم: پس از رفتن به k، بازگشت به دپو باید ممکن باشد
        time_at_k = max(l_k, arrival)
        if time_at_k + dist[k][0] > u_0 + 1e-9:
            return False

    return True
    # =========================================================================
    raise NotImplementedError("TODO [Phase 2]: Implement forward_check in phase2.py")


def order_candidates_mrv(
    instance: TSPTWInstance,
    current_node: int,
    current_time: float,
    unvisited: Set[int],
) -> List[int]:
    """
    Minimum Remaining Values (MRV) / Slack-Based Branch Ordering:
    Filters reachable unvisited customers (current_time + d(current_node, k) <= u_k)
    and sorts them in ascending order of remaining time slack:
        Slack(k) = u_k - max(l_k, current_time + d(current_node, k))
    (Tip: breaking ties by travel time d(current_node, k) or due date u_k avoids
     unnecessary long jumps across the map.)

    Ordering tightest-slack nodes first ensures urgent deadlines are satisfied
    before they expire and causes inevitable failures to occur higher in the search tree.

    Args:
        instance: TSPTWInstance object.
        current_node: Current node ID.
        current_time: Service start time at `current_node`.
        unvisited: Set of unvisited customer node IDs.

    Returns:
        Ordered list of feasible next customer node IDs to branch on.
    """
    # =========================================================================
    # TODO [Phase 2 - Part B]: Filter reachable unvisited nodes and sort by Slack / MRV.
    # =========================================================================
    dist = instance.dist_matrix
    windows = instance.time_windows

    candidates = []
    for k in unvisited:
        arrival = current_time + dist[current_node][k]
        l_k, u_k = windows[k]
        if arrival <= u_k + 1e-9:
            time_at_k = max(l_k, arrival)
            slack = u_k - time_at_k
            candidates.append((slack, dist[current_node][k], u_k, k))

    # مرتب‌سازی صعودی بر اساس slack، سپس فاصله، سپس due date
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    return [k for _, _, _, k in candidates]
    # =========================================================================
    raise NotImplementedError("TODO [Phase 2]: Implement order_candidates_mrv in phase2.py")


def solve_csp_backtracking(
    instance: TSPTWInstance,
    time_limit: float = DEFAULT_TIME_LIMIT,
    use_fc: bool = True,
    use_mrv: bool = True,
) -> List[int]:
    """
    Finds a feasible TSPTW tour using Backtracking Search enhanced with
    Forward Checking and MRV ordering.

    Note: The boolean flags `use_fc` and `use_mrv` are intentionally exposed so that
    Phase 4 (`ablation.py`) can systematically toggle each component on and off!

    Args:
        instance: TSPTWInstance object.
        time_limit: Maximum CPU time allowed (in seconds).
        use_fc: If True, apply `forward_check` before recursing into a branch.
        use_mrv: If True, order candidate branches using `order_candidates_mrv`.

    Returns:
        A valid tour [0, c_1, ..., c_n, 0] if found within `time_limit`,
        otherwise an empty list [] (indicating failure/timeout).
    """
    start_time = time.process_time()

    # =========================================================================
    # TODO [Phase 2 - Part C]: Implement recursive (or iterative) Backtracking Search.
    # Requirements:
    #   1. Enforce `time.process_time() - start_time < time_limit` inside the search loop
    #      so the solver exits cleanly when the CPU budget expires.
    #   2. Base case: When `unvisited` is empty, verify that returning to depot 0
    #      satisfies `current_time + d(current_node, 0) <= u_0`. If valid, return tour + [0].
    #   3. Recursive step:
    #      - Generate reachable candidate next nodes (`current_time + d(curr, nxt) <= u_nxt`):
    #          * If `use_mrv=True`, use `order_candidates_mrv(...)`.
    #          * If `use_mrv=False`, order reachable nodes by node ID or distance.
    #      - For each candidate `nxt`:
    #          * Compute `next_time = max(l_nxt, current_time + d(curr, nxt))`
    #          * If `use_fc` is True, call `forward_check(instance, nxt, next_time, unvisited - {nxt})`.
    #            Prune immediately if False!
    #          * Recurse; if a complete valid tour is returned, propagate it up immediately.
    # =========================================================================
    n = instance.num_nodes
    dist = instance.dist_matrix
    windows = instance.time_windows
    l_0, u_0 = windows[0]

    unvisited = set(range(1, n))
    tour = [0]
    timed_out = [False]

    def backtrack(current_node: int, current_time: float) -> bool:
        # بررسی اتمام بودجه زمانی CPU
        if time.process_time() - start_time >= time_limit:
            timed_out[0] = True
            return False

        # حالت پایه: همه مشتریان بازدید شده‌اند
        if not unvisited:
            if current_time + dist[current_node][0] <= u_0 + 1e-9:
                tour.append(0)
                return True
            return False

        # تولید نامزدها بر اساس MRV یا ترتیب ساده
        if use_mrv:
            candidates = order_candidates_mrv(instance, current_node, current_time, unvisited)
        else:
            candidates = []
            for k in unvisited:
                if current_time + dist[current_node][k] <= windows[k][1] + 1e-9:
                    candidates.append(k)
            candidates.sort()

        # بررسی بازگشتی نامزدها
        for nxt in candidates:
            if timed_out[0]:
                return False

            l_k, u_k = windows[nxt]
            arrival = current_time + dist[current_node][nxt]
            next_time = max(l_k, arrival)

            unvisited.discard(nxt)
            tour.append(nxt)

            # اعمال Forward Checking قبل از بازگشت
            if use_fc:
                fc_ok = forward_check(instance, nxt, next_time, unvisited)
            else:
                fc_ok = True

            if fc_ok and backtrack(nxt, next_time):
                return True

            # عقب‌گرد
            tour.pop()
            unvisited.add(nxt)

        return False

    if backtrack(0, 0.0):
        return tour
    return []
    # =========================================================================
    raise NotImplementedError("TODO [Phase 2]: Implement solve_csp_backtracking in phase2.py")


def main():
    parser = argparse.ArgumentParser(description="Phase 2: CSP Backtracking + FC + MRV for TSPTW")
    parser.add_argument("--data_dir", type=str, default="data", help="Root directory of datasets")
    parser.add_argument("--time_limit", type=float, default=DEFAULT_TIME_LIMIT, help="CPU time limit per instance")
    args = parser.parse_args()

    for split in ["050_medium", "050_hard"]:
        dataset_path = f"{args.data_dir}/{split}"
        instances = load_dataset(dataset_path)
        metrics = evaluate_solver_on_dataset(
            solve_csp_backtracking,
            instances,
            time_limit=args.time_limit,
            use_fc=True,
            use_mrv=True,
        )
        print(f"=== Phase 2 (CSP + FC + MRV) Results on {split} ===")
        print(f"  Feasible Tours : {metrics['feasible_count']}/{metrics['total_instances']}")
        print(f"  Failure Rate   : {metrics['failure_rate']:.2f}%")
        print(f"  Average Cost   : {metrics['avg_cost']}")
        print(f"  Gap to LKH3    : {metrics['avg_gap']}%")
        print(f"  Avg CPU Time   : {metrics['avg_time']:.4f}s\n")


if __name__ == "__main__":
    main()