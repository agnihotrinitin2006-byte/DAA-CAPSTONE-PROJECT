"""
Core data models for the Mini-Courier Planner Capstone Project.

Defines clean, typed structures for parcels, delivery network graphs,
packing plans, shortest-path routes, and the final integrated output.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Parcel:
    """Represents a single courier parcel awaiting dispatch."""

    parcel_id: str
    destination: str
    weight: int
    priority: int  # Higher integer means higher urgency/value (e.g., 1..100)
    deadline_hours: float  # Lower value means earlier delivery deadline
    description: str = ""

    def sort_key(self) -> Tuple[float, int, int, str]:
        """
        Primary prioritization key:
        1. Earliest delivery deadline first (ascending deadline_hours)
        2. Higher priority score first (descending priority -> negated)
        3. Lighter parcel first for tie-breaking (ascending weight)
        4. Lexicographical parcel_id for deterministic ordering
        """
        return (self.deadline_hours, -self.priority, self.weight, self.parcel_id)


@dataclass
class DeliveryGraph:
    """
    Weighted undirected road network connecting the Depot and customer stops.
    Stored as an adjacency list: node -> list of (neighbor, distance).
    Optional 2D coordinates are stored for visualization and route diagrams.
    """

    depot: str
    adjacency: Dict[str, List[Tuple[str, float]]] = field(default_factory=dict)
    coordinates: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    def add_node(self, node: str, coord: Optional[Tuple[float, float]] = None) -> None:
        if node not in self.adjacency:
            self.adjacency[node] = []
        if coord is not None:
            self.coordinates[node] = coord

    def add_edge(self, u: str, v: str, weight: float, bidirectional: bool = True) -> None:
        if weight < 0:
            raise ValueError(f"Edge weight must be non-negative for Dijkstra's algorithm: {weight}")
        self.add_node(u)
        self.add_node(v)
        self.adjacency[u].append((v, float(weight)))
        if bidirectional and u != v:
            self.adjacency[v].append((u, float(weight)))

    @property
    def num_nodes(self) -> int:
        return len(self.adjacency)

    @property
    def num_edges(self) -> int:
        # Each undirected edge appears twice in adjacency lists (excluding self-loops).
        total_directed = sum(len(neighbors) for neighbors in self.adjacency.values())
        return total_directed // 2


@dataclass
class PackingPlan:
    """Result of Phase 2: Parcel prioritization and 0/1 Knapsack optimization."""

    capacity: int
    sorted_parcels: List[Parcel]
    selected_parcels: List[Parcel]
    rejected_parcels: List[Parcel]
    total_weight: int
    total_priority_value: int
    dp_table: Optional[List[List[int]]] = None
    sort_comparisons: int = 0
    sort_time_ms: float = 0.0
    knapsack_time_ms: float = 0.0

    @property
    def utilization_percent(self) -> float:
        if self.capacity <= 0:
            return 0.0
        return (self.total_weight / self.capacity) * 100.0


@dataclass
class RoutePlan:
    """Result of Phase 3: Dijkstra shortest paths and Nearest-Neighbor TSP tour."""

    depot: str
    stops_to_visit: List[str]
    stop_sequence: List[str]  # Ordered tour starting and ending at depot
    total_distance: float
    leg_details: List[Tuple[str, str, float, List[str]]]  # (from, to, dist, node_path)
    expanded_path: List[str]
    dijkstra_time_ms: float = 0.0
    tsp_time_ms: float = 0.0
    two_opt_sequence: Optional[List[str]] = None
    two_opt_distance: Optional[float] = None
    exact_tsp_sequence: Optional[List[str]] = None
    exact_tsp_distance: Optional[float] = None


@dataclass
class PlannerResult:
    """Combined output of the Mini-Courier Planner pipeline."""

    dataset_name: str
    packing_plan: PackingPlan
    route_plan: RoutePlan
    total_time_ms: float
