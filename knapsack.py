"""
Phase 2 (Part B): 0/1 Knapsack Dynamic Programming for Box Filling.

Determines the optimal subset of prioritized parcels that fits within
the courier vehicle's weight capacity W while maximizing total priority score.

Includes:
1. Classic 2D DP Table (O(n * W) time, O(n * W) space) with backtracking
   and formatted DP table output for Phase 2 evidence & Viva tracing.
2. Space-Optimized 1D DP (O(n * W) time, O(W) space) for Phase 4 benchmarking
   and optimization comparison.
"""

from typing import Dict, List, Tuple

from src.models import Parcel


def knapsack_01_dp(
    parcels: List[Parcel],
    capacity: int,
    keep_table: bool = True,
) -> Tuple[List[Parcel], List[Parcel], int, int, List[List[int]]]:
    """
    Exact 0/1 Knapsack via bottom-up 2D Dynamic Programming.

    Recurrence:
        dp[i][w] = max(
            dp[i - 1][w],                                  # Exclude parcel i-1
            dp[i - 1][w - weight_i] + priority_i           # Include parcel i-1 (if weight_i <= w)
        )

    Because parcels are passed in prioritized order (from Merge Sort),
    when two subsets tie on total priority value, preferring exclusion when
    `dp[i - 1][w] > dp[i - 1][w - wt] + val` vs `>=` affects tie-breaking.
    By traversing items carefully during backtracking, we recover an exact
    optimal subset cleanly.

    Returns:
        (selected_parcels, rejected_parcels, total_weight, total_value, dp_table)
    """
    if capacity < 0:
        raise ValueError(f"Vehicle capacity must be non-negative, got {capacity}")

    n = len(parcels)
    if n == 0 or capacity == 0:
        empty_table = [[0] * (capacity + 1) for _ in range(n + 1)] if keep_table else []
        return [], list(parcels), 0, 0, empty_table

    # Build (n + 1) x (capacity + 1) DP table
    dp: List[List[int]] = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        parcel = parcels[i - 1]
        wt = parcel.weight
        val = parcel.priority
        if wt < 0:
            raise ValueError(f"Parcel {parcel.parcel_id} has negative weight: {wt}")

        prev_row = dp[i - 1]
        curr_row = dp[i]
        for w in range(capacity + 1):
            exclude_val = prev_row[w]
            if wt <= w:
                include_val = prev_row[w - wt] + val
                curr_row[w] = include_val if include_val > exclude_val else exclude_val
            else:
                curr_row[w] = exclude_val

    # Backtrack from dp[n][capacity] to identify chosen parcels
    selected_indices = set()
    w = capacity
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            # Parcel i - 1 was included
            selected_indices.add(i - 1)
            w -= parcels[i - 1].weight

    selected: List[Parcel] = []
    rejected: List[Parcel] = []
    for idx, parcel in enumerate(parcels):
        if idx in selected_indices:
            selected.append(parcel)
        else:
            rejected.append(parcel)

    total_weight = sum(p.weight for p in selected)
    total_value = dp[n][capacity]

    return selected, rejected, total_weight, total_value, (dp if keep_table else [])


def knapsack_01_space_optimized(
    parcels: List[Parcel],
    capacity: int,
) -> Tuple[int, Dict[str, int]]:
    """
    Space-optimized 1D Dynamic Programming (O(W) auxiliary space) for Phase 4
    benchmarking comparison against the full 2D DP table.

    Note: Iterates capacity backwards (w from W down to wt) so each parcel
    is considered at most once (0/1 constraint).

    Returns:
        (max_priority_value, metrics_dict)
    """
    if capacity < 0:
        raise ValueError(f"Vehicle capacity must be non-negative, got {capacity}")

    dp = [0] * (capacity + 1)
    cell_updates = 0

    for parcel in parcels:
        wt = parcel.weight
        val = parcel.priority
        if wt <= capacity:
            for w in range(capacity, wt - 1, -1):
                candidate = dp[w - wt] + val
                if candidate > dp[w]:
                    dp[w] = candidate
                cell_updates += 1

    return dp[capacity], {"cell_updates": cell_updates, "memory_cells": capacity + 1}


def format_dp_table(
    dp: List[List[int]],
    parcels: List[Parcel],
    max_cols: int = 20,
) -> str:
    """
    Render the 2D DP table as a readable ASCII matrix for reports and Viva trace.
    If capacity exceeds max_cols, displays a sampled/truncated view cleanly.
    """
    if not dp:
        return "(DP table omitted for large dataset)"

    num_rows = len(dp)
    total_cols = len(dp[0])  # capacity + 1

    if total_cols <= max_cols + 1:
        col_indices = list(range(total_cols))
        truncated = False
    else:
        step = max(1, (total_cols - 1) // max_cols)
        col_indices = list(range(0, total_cols, step))
        if col_indices[-1] != total_cols - 1:
            col_indices.append(total_cols - 1)
        truncated = True

    label_width = 16
    col_width = 4

    header = f"{'Item (wt,val)':<{label_width}} | " + " ".join(f"{c:>{col_width}}" for c in col_indices)
    separator = "-" * len(header)
    lines = [header, separator]

    for i in range(num_rows):
        if i == 0:
            row_label = "0 (none)"
        else:
            p = parcels[i - 1]
            row_label = f"{p.parcel_id} ({p.weight},{p.priority})"
        row_label = row_label[:label_width]
        row_vals = " ".join(f"{dp[i][c]:>{col_width}}" for c in col_indices)
        lines.append(f"{row_label:<{label_width}} | {row_vals}")

    if truncated:
        lines.append(f"(Showing sampled capacity columns 0..{total_cols - 1})")
    return "\n".join(lines)
