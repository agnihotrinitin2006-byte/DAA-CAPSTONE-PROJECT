"""
Phase 3: Graph Processing, Dijkstra's Shortest Path & Nearest-Neighbor TSP.

Implements:
1. Dijkstra's Algorithm using a binary min-heap (heapq) for O((V + E) log V)
   single-source shortest paths with predecessor-based path reconstruction.
2. Pairwise Shortest-Path Matrix builder across the Depot and selected stops.
3. Nearest-Neighbor TSP Approximation (O(k^2)) to construct an ordered
   delivery tour starting and ending at the Depot.
4. Optional 2-Opt Local Search improvement (Phase 4 optimization demo).
5. Exact Brute-Force TSP (for small k <= 8 stops) to evaluate the approximation
   ratio against the true global optimum.
"""

import heapq
import itertools
from typing import Dict, List, Optional, Tuple

from src.models import DeliveryGraph


def dijkstra(
    graph: DeliveryGraph,
    source: str,
) -> Tuple[Dict[str, float], Dict[str, Optional[str]]]:
    """
    Compute shortest paths from `source` to all reachable nodes in `graph`.

    Time Complexity:  O((V + E) log V) using binary min-heap (heapq).
    Space Complexity: O(V) for distance and predecessor dictionaries.

    Returns:
        (distances, predecessors)
    """
    if source not in graph.adjacency:
        raise ValueError(f"Source node '{source}' does not exist in the delivery graph.")

    distances: Dict[str, float] = {node: float("inf") for node in graph.adjacency}
    predecessors: Dict[str, Optional[str]] = {node: None for node in graph.adjacency}
    distances[source] = 0.0

    # Min-heap entries: (current_distance, node_id)
    pq: List[Tuple[float, str]] = [(0.0, source)]

    while pq:
        curr_dist, u = heapq.heappop(pq)

        # Skip stale heap entries
        if curr_dist > distances[u]:
            continue

        for v, weight in graph.adjacency[u]:
            new_dist = curr_dist + weight
            if new_dist < distances[v]:
                distances[v] = new_dist
                predecessors[v] = u
                heapq.heappush(pq, (new_dist, v))

    return distances, predecessors


def reconstruct_path(
    predecessors: Dict[str, Optional[str]],
    source: str,
    target: str,
) -> List[str]:
    """Reconstruct shortest node sequence from `source` to `target`."""
    if source == target:
        return [source]

    path: List[str] = []
    curr: Optional[str] = target
    while curr is not None:
        path.append(curr)
        if curr == source:
            break
        curr = predecessors.get(curr)

    if not path or path[-1] != source:
        raise ValueError(f"No path exists from '{source}' to '{target}' in the road network.")

    path.reverse()
    return path


def build_stop_distance_matrix(
    graph: DeliveryGraph,
    required_nodes: List[str],
) -> Tuple[
    Dict[Tuple[str, str], float],
    Dict[Tuple[str, str], List[str]],
]:
    """
    Run Dijkstra from each node in `required_nodes` (Depot + selected stops)
    to obtain shortest distances and road paths between every pair of stops.

    Time Complexity: O(k * (V + E) log V) where k = len(required_nodes).
    """
    dist_matrix: Dict[Tuple[str, str], float] = {}
    path_matrix: Dict[Tuple[str, str], List[str]] = {}

    unique_nodes = list(dict.fromkeys(required_nodes))
    for src in unique_nodes:
        distances, preds = dijkstra(graph, src)
        for dst in unique_nodes:
            if distances[dst] == float("inf"):
                raise ValueError(
                    f"Delivery stop '{dst}' is unreachable from '{src}'."
                )
            dist_matrix[(src, dst)] = distances[dst]
            path_matrix[(src, dst)] = reconstruct_path(preds, src, dst)

    return dist_matrix, path_matrix


def compute_tour_length(
    tour: List[str],
    dist_matrix: Dict[Tuple[str, str], float],
) -> float:
    """Compute total distance of a closed tour [depot, s1, s2, ..., depot]."""
    total = 0.0
    for i in range(len(tour) - 1):
        total += dist_matrix[(tour[i], tour[i + 1])]
    return total


def nearest_neighbor_tsp(
    depot: str,
    stops: List[str],
    dist_matrix: Dict[Tuple[str, str], float],
) -> Tuple[List[str], float]:
    """
    Nearest-Neighbor Greedy Approximation for the Traveling Salesperson Problem (TSP).

    Algorithm:
    1. Start at `depot`.
    2. Repeatedly move to the closest unvisited stop according to `dist_matrix`.
    3. Return to `depot` once all stops have been visited.

    Time Complexity:  O(k^2) where k is the number of stops.
    Space Complexity: O(k).
    """
    unvisited = set(stops)
    unvisited.discard(depot)

    tour = [depot]
    current = depot
    total_distance = 0.0

    while unvisited:
        # Deterministic tie-breaking by (distance, stop_name)
        next_stop = min(unvisited, key=lambda s: (dist_matrix[(current, s)], s))
        total_distance += dist_matrix[(current, next_stop)]
        tour.append(next_stop)
        unvisited.remove(next_stop)
        current = next_stop

    # Return to depot
    if len(tour) > 1 or stops:
        total_distance += dist_matrix[(current, depot)]
        tour.append(depot)

    return tour, total_distance


def two_opt_improve(
    tour: List[str],
    dist_matrix: Dict[Tuple[str, str], float],
) -> Tuple[List[str], float]:
    """
    2-Opt Local Search optimization on an existing TSP tour (Phase 4 enhancement).
    Repeatedly reverses route segments [i:j+1] whenever doing so strictly
    reduces total tour distance, keeping depot endpoints fixed.
    """
    if len(tour) <= 4:
        return list(tour), compute_tour_length(tour, dist_matrix)

    best_tour = list(tour)
    best_dist = compute_tour_length(best_tour, dist_matrix)
    improved = True

    while improved:
        improved = False
        # Indices 1 .. len(best_tour)-2 are customer stops (0 and -1 are depot)
        for i in range(1, len(best_tour) - 2):
            for j in range(i + 1, len(best_tour) - 1):
                a, b = best_tour[i - 1], best_tour[i]
                c, d = best_tour[j], best_tour[j + 1]
                old_cost = dist_matrix[(a, b)] + dist_matrix[(c, d)]
                new_cost = dist_matrix[(a, c)] + dist_matrix[(b, d)]
                if new_cost + 1e-9 < old_cost:
                    best_tour[i : j + 1] = reversed(best_tour[i : j + 1])
                    best_dist = best_dist - old_cost + new_cost
                    improved = True
                    break
            if improved:
                break

    return best_tour, best_dist


def exact_tsp_bruteforce(
    depot: str,
    stops: List[str],
    dist_matrix: Dict[Tuple[str, str], float],
    max_stops: int = 8,
) -> Optional[Tuple[List[str], float]]:
    """
    Exact TSP solver via exhaustive permutation search for small stop counts (k <= max_stops).
    Used in Phase 3/4 to measure the approximation ratio of Nearest-Neighbor TSP.
    """
    unique_stops = [s for s in dict.fromkeys(stops) if s != depot]
    if len(unique_stops) > max_stops:
        return None
    if not unique_stops:
        return [depot], 0.0

    best_tour: Optional[List[str]] = None
    best_dist = float("inf")

    for perm in itertools.permutations(unique_stops):
        candidate = [depot, *perm, depot]
        dist = compute_tour_length(candidate, dist_matrix)
        if dist < best_dist:
            best_dist = dist
            best_tour = candidate

    return (best_tour, best_dist) if best_tour is not None else None


def expand_tour_paths(
    tour: List[str],
    path_matrix: Dict[Tuple[str, str], List[str]],
    dist_matrix: Dict[Tuple[str, str], float],
) -> Tuple[List[Tuple[str, str, float, List[str]]], List[str]]:
    """
    Expand a high-level stop tour [D0, C2, C5, D0] into:
    1. Per-leg details: [(from_stop, to_stop, leg_distance, shortest_node_path), ...]
    2. Full continuous road-by-road node sequence without duplicate junction nodes.
    """
    if len(tour) <= 1:
        return [], list(tour)

    legs: List[Tuple[str, str, float, List[str]]] = []
    expanded: List[str] = []

    for i in range(len(tour) - 1):
        u, v = tour[i], tour[i + 1]
        leg_dist = dist_matrix[(u, v)]
        leg_path = path_matrix[(u, v)]
        legs.append((u, v, leg_dist, leg_path))
        if not expanded:
            expanded.extend(leg_path)
        else:
            expanded.extend(leg_path[1:])

    return legs, expanded
