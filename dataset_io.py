"""
Dataset Loading, Validation, and Synthetic Dataset Generator.

Supports:
1. Loading JSON datasets (parcels, capacity, graph nodes, coordinates, edges)
   for reproducible demos and unseen Viva datasets.
2. Deterministic synthetic dataset generation for arbitrary sizes (n parcels, V nodes)
   used in Phase 4 performance benchmarking and generating small/medium/large datasets.
"""

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

from src.models import DeliveryGraph, Parcel


def load_dataset_json(filepath: str | Path) -> Tuple[str, int, List[Parcel], DeliveryGraph]:
    """
    Load and validate a courier dataset from a JSON file.

    Expected JSON structure:
    {
      "name": "...",
      "vehicle_capacity": 15,
      "depot": "D0",
      "nodes": {"D0": [0, 0], "C1": [2, 5], ...},  # or list of node ids
      "edges": [["D0", "C1", 4.5], ...],
      "parcels": [
        {"parcel_id": "P1", "destination": "C1", "weight": 4, "priority": 40, "deadline_hours": 2.0},
        ...
      ]
    }
    """
    path = Path(filepath)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    name = str(data.get("name", path.stem))
    capacity = int(data["vehicle_capacity"])
    depot = str(data.get("depot", "D0"))

    graph = DeliveryGraph(depot=depot)
    raw_nodes = data.get("nodes", {})
    if isinstance(raw_nodes, dict):
        for node_id, coords in raw_nodes.items():
            coord_tuple = (float(coords[0]), float(coords[1])) if coords else None
            graph.add_node(str(node_id), coord=coord_tuple)
    elif isinstance(raw_nodes, list):
        for node_id in raw_nodes:
            graph.add_node(str(node_id))

    for edge in data["edges"]:
        u, v, w = str(edge[0]), str(edge[1]), float(edge[2])
        graph.add_edge(u, v, w, bidirectional=True)

    parcels: List[Parcel] = []
    for item in data["parcels"]:
        dest = str(item["destination"])
        if dest not in graph.adjacency:
            raise ValueError(f"Parcel {item['parcel_id']} references unknown destination '{dest}'.")
        parcels.append(
            Parcel(
                parcel_id=str(item["parcel_id"]),
                destination=dest,
                weight=int(item["weight"]),
                priority=int(item["priority"]),
                deadline_hours=float(item["deadline_hours"]),
                description=str(item.get("description", "")),
            )
        )

    return name, capacity, parcels, graph


def save_dataset_json(
    filepath: str | Path,
    name: str,
    capacity: int,
    parcels: List[Parcel],
    graph: DeliveryGraph,
) -> None:
    """Serialize a courier problem instance to JSON."""
    payload = {
        "name": name,
        "vehicle_capacity": capacity,
        "depot": graph.depot,
        "nodes": {
            node: list(graph.coordinates[node]) if node in graph.coordinates else None
            for node in graph.adjacency
        },
        "edges": [],
        "parcels": [
            {
                "parcel_id": p.parcel_id,
                "destination": p.destination,
                "weight": p.weight,
                "priority": p.priority,
                "deadline_hours": p.deadline_hours,
                "description": p.description,
            }
            for p in parcels
        ],
    }

    seen_edges = set()
    for u, neighbors in graph.adjacency.items():
        for v, w in neighbors:
            edge_key = tuple(sorted((u, v)))
            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                payload["edges"].append([u, v, round(w, 2)])

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def generate_synthetic_dataset(
    name: str,
    num_parcels: int,
    num_nodes: int,
    vehicle_capacity: int,
    seed: int = 42,
    edge_density: float = 0.25,
) -> Tuple[str, int, List[Parcel], DeliveryGraph]:
    """
    Generate a connected weighted road graph and random courier parcel workload.
    First builds a spanning tree so every node is guaranteed reachable from Depot D0,
    then adds extra cross-road shortcuts based on `edge_density`.
    """
    if num_nodes < 2:
        raise ValueError("num_nodes must be >= 2 (depot + at least 1 customer node).")

    rng = random.Random(seed)
    depot = "D0"
    graph = DeliveryGraph(depot=depot)

    # Place depot near center of a 100x100 city grid and customers around it
    node_ids = [depot] + [f"C{i}" for i in range(1, num_nodes)]
    graph.add_node(depot, coord=(50.0, 50.0))
    for node_id in node_ids[1:]:
        graph.add_node(
            node_id,
            coord=(round(rng.uniform(5.0, 95.0), 1), round(rng.uniform(5.0, 95.0), 1)),
        )

    def euclid(a: str, b: str) -> float:
        ax, ay = graph.coordinates[a]
        bx, by = graph.coordinates[b]
        # Road distance >= Euclidean distance (tortuosity factor 1.05..1.35)
        base = math.hypot(ax - bx, ay - by)
        return round(max(1.0, base * rng.uniform(1.05, 1.35)), 2)

    existing_edges = set()

    # Step 1: Random spanning tree guarantees graph connectivity
    shuffled = node_ids[1:]
    rng.shuffle(shuffled)
    connected = [depot]
    for node in shuffled:
        parent = rng.choice(connected)
        w = euclid(parent, node)
        graph.add_edge(parent, node, w)
        existing_edges.add(tuple(sorted((parent, node))))
        connected.append(node)

    # Step 2: Add extra road connections for alternative shortest paths
    possible_pairs = [
        (node_ids[i], node_ids[j])
        for i in range(num_nodes)
        for j in range(i + 1, num_nodes)
        if tuple(sorted((node_ids[i], node_ids[j]))) not in existing_edges
    ]
    rng.shuffle(possible_pairs)
    target_extra = max(1, int(len(possible_pairs) * min(edge_density, 0.5)))
    # Cap extra edges on large graphs so adjacency remains realistic sparse road network (~4-6 deg)
    max_realistic_extra = num_nodes * 3
    for u, v in possible_pairs[: min(target_extra, max_realistic_extra)]:
        graph.add_edge(u, v, euclid(u, v))

    # Step 3: Generate parcels assigned to customer stops
    customer_nodes = node_ids[1:]
    parcels: List[Parcel] = []
    max_item_weight = max(2, min(15, vehicle_capacity // 3 if vehicle_capacity >= 6 else vehicle_capacity))
    for idx in range(1, num_parcels + 1):
        parcels.append(
            Parcel(
                parcel_id=f"P{idx:03d}" if num_parcels >= 100 else f"P{idx}",
                destination=rng.choice(customer_nodes),
                weight=rng.randint(1, max_item_weight),
                priority=rng.randint(10, 100),
                deadline_hours=round(rng.choice([1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 24.0]), 1),
                description=f"Order #{idx}",
            )
        )

    return name, vehicle_capacity, parcels, graph
