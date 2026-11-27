"""
Integrated Mini-Courier Planner Pipeline (Phases 1-3).

Orchestrates the full algorithmic workflow:
1. Phase 2A: Prioritize parcels by deadline & urgency using Merge Sort (or Quick Sort).
2. Phase 2B: Select optimal packing plan within vehicle capacity W via 0/1 Knapsack DP.
3. Phase 3A: Compute shortest paths between Depot and selected stops via Dijkstra's Algorithm.
4. Phase 3B: Build ordered delivery route via Nearest-Neighbor TSP Approximation
             (+ optional 2-Opt refinement and Exact TSP benchmark for small stop sets).
"""

import time
from typing import Callable, Dict, List, Tuple

from src.graph_routing import (
    build_stop_distance_matrix,
    exact_tsp_bruteforce,
    expand_tour_paths,
    nearest_neighbor_tsp,
    two_opt_improve,
)
from src.knapsack import format_dp_table, knapsack_01_dp
from src.models import DeliveryGraph, PackingPlan, Parcel, PlannerResult, RoutePlan
from src.sorting import insertion_sort, merge_sort, quick_sort

SORT_ALGORITHMS: Dict[str, Callable] = {
    "merge_sort": merge_sort,
    "quick_sort": quick_sort,
    "insertion_sort": insertion_sort,
}


class MiniCourierPlanner:
    """End-to-end algorithmic planner combining sorting, DP, Dijkstra, and TSP."""

    def __init__(self, sort_algorithm: str = "merge_sort") -> None:
        if sort_algorithm not in SORT_ALGORITHMS:
            raise ValueError(
                f"Unknown sort algorithm '{sort_algorithm}'. Choose from: {list(SORT_ALGORITHMS)}"
            )
        self.sort_algorithm = sort_algorithm

    def plan(
        self,
        dataset_name: str,
        parcels: List[Parcel],
        graph: DeliveryGraph,
        vehicle_capacity: int,
        keep_dp_table: bool = True,
        compute_exact_tsp_up_to: int = 8,
    ) -> PlannerResult:
        """Execute the full Mini-Courier Planner pipeline and collect runtime metrics."""
        t_start = time.perf_counter()

        # --- Phase 2A: Parcel Prioritization (Sorting) ---
        sort_fn = SORT_ALGORITHMS[self.sort_algorithm]
        t0 = time.perf_counter()
        sorted_parcels, sort_metrics = sort_fn(parcels, key=lambda p: p.sort_key())
        sort_time_ms = (time.perf_counter() - t0) * 1000.0

        # --- Phase 2B: Optimal Box Filling (0/1 Knapsack DP) ---
        t1 = time.perf_counter()
        selected, rejected, total_weight, total_value, dp_table = knapsack_01_dp(
            sorted_parcels, vehicle_capacity, keep_table=keep_dp_table
        )
        knapsack_time_ms = (time.perf_counter() - t1) * 1000.0

        packing_plan = PackingPlan(
            capacity=vehicle_capacity,
            sorted_parcels=sorted_parcels,
            selected_parcels=selected,
            rejected_parcels=rejected,
            total_weight=total_weight,
            total_priority_value=total_value,
            dp_table=dp_table if keep_dp_table else None,
            sort_comparisons=sort_metrics.get("comparisons", 0),
            sort_time_ms=sort_time_ms,
            knapsack_time_ms=knapsack_time_ms,
        )

        # --- Phase 3A: Shortest Paths via Dijkstra ---
        # Unique customer stops needed for the selected parcels
        unique_stops = list(
            dict.fromkeys(p.destination for p in selected if p.destination != graph.depot)
        )
        required_nodes = [graph.depot, *unique_stops]

        t2 = time.perf_counter()
        dist_matrix, path_matrix = build_stop_distance_matrix(graph, required_nodes)
        dijkstra_time_ms = (time.perf_counter() - t2) * 1000.0

        # --- Phase 3B: Route Planning via Nearest-Neighbor TSP ---
        t3 = time.perf_counter()
        nn_tour, nn_dist = nearest_neighbor_tsp(graph.depot, unique_stops, dist_matrix)
        tsp_time_ms = (time.perf_counter() - t3) * 1000.0

        leg_details, expanded_path = expand_tour_paths(nn_tour, path_matrix, dist_matrix)

        # Optional Phase 4 optimization: 2-Opt local search refinement
        two_opt_tour, two_opt_dist = two_opt_improve(nn_tour, dist_matrix)

        # Optional Exact TSP check for small stop counts to measure approximation ratio
        exact_res = exact_tsp_bruteforce(
            graph.depot, unique_stops, dist_matrix, max_stops=compute_exact_tsp_up_to
        )
        exact_tour = exact_res[0] if exact_res else None
        exact_dist = exact_res[1] if exact_res else None

        route_plan = RoutePlan(
            depot=graph.depot,
            stops_to_visit=unique_stops,
            stop_sequence=nn_tour,
            total_distance=nn_dist,
            leg_details=leg_details,
            expanded_path=expanded_path,
            dijkstra_time_ms=dijkstra_time_ms,
            tsp_time_ms=tsp_time_ms,
            two_opt_sequence=two_opt_tour,
            two_opt_distance=two_opt_dist,
            exact_tsp_sequence=exact_tour,
            exact_tsp_distance=exact_dist,
        )

        total_time_ms = (time.perf_counter() - t_start) * 1000.0
        return PlannerResult(
            dataset_name=dataset_name,
            packing_plan=packing_plan,
            route_plan=route_plan,
            total_time_ms=total_time_ms,
        )


def format_planner_report(result: PlannerResult, include_dp_table: bool = True) -> str:
    """Format a complete, readable report of Phases 2 & 3 for console or trace logs."""
    pack = result.packing_plan
    route = result.route_plan

    lines: List[str] = []
    lines.append("=" * 78)
    lines.append(f"MINI-COURIER PLANNER REPORT | Dataset: {result.dataset_name}")
    lines.append("=" * 78)

    # --- Phase 2A ---
    lines.append("\n[PHASE 2A] PARCEL PRIORITIZATION (MERGE SORT)")
    lines.append(
        f"Total Parcels: {len(pack.sorted_parcels)} | "
        f"Comparisons: {pack.sort_comparisons} | "
        f"Time: {pack.sort_time_ms:.4f} ms"
    )
    lines.append(
        f"{'Rank':<5} {'ID':<8} {'Dest':<8} {'Deadline(h)':<12} {'Priority':<9} {'Weight':<7}"
    )
    lines.append("-" * 55)
    display_sorted = pack.sorted_parcels[:20]
    for rank, p in enumerate(display_sorted, start=1):
        lines.append(
            f"{rank:<5} {p.parcel_id:<8} {p.destination:<8} "
            f"{p.deadline_hours:<12.1f} {p.priority:<9} {p.weight:<7}"
        )
    if len(pack.sorted_parcels) > 20:
        lines.append(f"... ({len(pack.sorted_parcels) - 20} more parcels omitted)")

    # --- Phase 2B ---
    lines.append("\n[PHASE 2B] BOX FILLING / PACKING PLAN (0/1 KNAPSACK DP)")
    lines.append(
        f"Vehicle Capacity: {pack.capacity} | "
        f"Selected: {len(pack.selected_parcels)}/{len(pack.sorted_parcels)} | "
        f"Weight Used: {pack.total_weight}/{pack.capacity} ({pack.utilization_percent:.1f}%) | "
        f"Total Priority Value: {pack.total_priority_value} | "
        f"Time: {pack.knapsack_time_ms:.4f} ms"
    )

    if include_dp_table and pack.dp_table and len(pack.sorted_parcels) <= 15:
        lines.append("\nDP Table dp[i][w]:")
        lines.append(format_dp_table(pack.dp_table, pack.sorted_parcels, max_cols=16))

    lines.append("\nSelected Parcels for This Trip:")
    for p in pack.selected_parcels[:25]:
        lines.append(
            f"  + {p.parcel_id} -> {p.destination} "
            f"(wt={p.weight}, priority={p.priority}, deadline={p.deadline_hours}h)"
        )
    if len(pack.selected_parcels) > 25:
        lines.append(f"  ... (+{len(pack.selected_parcels) - 25} more selected parcels)")

    if pack.rejected_parcels:
        lines.append(f"\nDeferred / Rejected Parcels ({len(pack.rejected_parcels)}):")
        for p in pack.rejected_parcels[:15]:
            reason = (
                "exceeds vehicle capacity"
                if p.weight > pack.capacity
                else "lower priority/weight efficiency for remaining capacity"
            )
            lines.append(
                f"  - {p.parcel_id} -> {p.destination} "
                f"(wt={p.weight}, priority={p.priority}, deadline={p.deadline_hours}h) [{reason}]"
            )
        if len(pack.rejected_parcels) > 15:
            lines.append(f"  ... ({len(pack.rejected_parcels) - 15} more deferred parcels)")

    # --- Phase 3 ---
    lines.append("\n[PHASE 3] ROUTE PLANNING (DIJKSTRA + NEAREST-NEIGHBOR TSP)")
    lines.append(
        f"Depot: {route.depot} | Unique Delivery Stops: {len(route.stops_to_visit)} | "
        f"Dijkstra Time: {route.dijkstra_time_ms:.4f} ms | "
        f"NN-TSP Time: {route.tsp_time_ms:.4f} ms"
    )
    lines.append("Ordered Stop Sequence (Nearest-Neighbor TSP):")
    lines.append("  " + " -> ".join(route.stop_sequence))
    lines.append(f"Total NN-TSP Route Distance: {route.total_distance:.2f} km")

    lines.append("\nShortest-Path Legs (via Dijkstra):")
    for u, v, dist, path in route.leg_details:
        lines.append(f"  {u} -> {v} : {dist:.2f} km via [{' -> '.join(path)}]")

    lines.append("\nFull Expanded Road Path:")
    lines.append("  " + " -> ".join(route.expanded_path))

    if route.two_opt_distance is not None and route.two_opt_sequence is not None:
        improvement = route.total_distance - route.two_opt_distance
        pct = (improvement / route.total_distance * 100.0) if route.total_distance > 0 else 0.0
        lines.append(
            f"\n[Phase 4 Optimization] 2-Opt Refined Route: {route.two_opt_distance:.2f} km "
            f"(saved {improvement:.2f} km / {pct:.2f}%)"
        )
        if improvement > 1e-9:
            lines.append("  Refined Sequence: " + " -> ".join(route.two_opt_sequence))

    if route.exact_tsp_distance is not None and route.exact_tsp_sequence is not None:
        ratio = (
            route.total_distance / route.exact_tsp_distance
            if route.exact_tsp_distance > 0
            else 1.0
        )
        lines.append(
            f"[Validation] Exact Brute-Force Optimal Tour: {route.exact_tsp_distance:.2f} km "
            f"| NN Approximation Ratio: {ratio:.3f}x"
        )
        lines.append("  Exact Sequence:   " + " -> ".join(route.exact_tsp_sequence))

    lines.append(f"\nTotal End-to-End Pipeline Runtime: {result.total_time_ms:.4f} ms")
    lines.append("=" * 78)
    return "\n".join(lines)
