"""
Mini-Courier Planner — Main CLI & Interactive Entry Point.

Course: Design & Analysis of Algorithms (ETCCDA302)
K.R. Mangalam University

Usage Examples:
    python main.py                          # Interactive menu for demonstration/Viva
    python main.py --dataset small          # Run Small Viva-traceable dataset
    python main.py --dataset medium         # Run Medium dataset
    python main.py --dataset large          # Run Large dataset
    python main.py --input custom.json      # Run any unseen JSON dataset
    python main.py --benchmark              # Run Phase 4 benchmarks & generate charts
    python main.py --generate-datasets      # (Re)generate medium & large sample JSON files
"""

import argparse
import sys
from pathlib import Path

from src.benchmark import run_benchmark_suite
from src.dataset_io import generate_synthetic_dataset, load_dataset_json, save_dataset_json
from src.planner import MiniCourierPlanner, format_planner_report
from src.visualizer import render_route_map

ROOT_DIR = Path(__file__).resolve().parent
DATASETS_DIR = ROOT_DIR / "datasets"
OUTPUTS_DIR = ROOT_DIR / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
TRACES_DIR = OUTPUTS_DIR / "traces"


def ensure_sample_datasets() -> None:
    """Create medium and large datasets deterministically if they do not exist."""
    medium_path = DATASETS_DIR / "medium_courier.json"
    if not medium_path.exists():
        name, cap, parcels, graph = generate_synthetic_dataset(
            name="Medium Courier Workload (35 Parcels, 18 Locations)",
            num_parcels=35,
            num_nodes=18,
            vehicle_capacity=45,
            seed=2026,
            edge_density=0.25,
        )
        save_dataset_json(medium_path, name, cap, parcels, graph)

    large_path = DATASETS_DIR / "large_courier.json"
    if not large_path.exists():
        name, cap, parcels, graph = generate_synthetic_dataset(
            name="Large Courier Workload (150 Parcels, 60 Locations)",
            num_parcels=150,
            num_nodes=60,
            vehicle_capacity=120,
            seed=4096,
            edge_density=0.15,
        )
        save_dataset_json(large_path, name, cap, parcels, graph)


def run_single_dataset(dataset_path: Path, sort_algo: str = "merge_sort", save_trace: bool = True) -> None:
    """Load a dataset JSON, execute the full planner pipeline, print & save results."""
    name, capacity, parcels, graph = load_dataset_json(dataset_path)
    planner = MiniCourierPlanner(sort_algorithm=sort_algo)
    result = planner.plan(
        dataset_name=name,
        parcels=parcels,
        graph=graph,
        vehicle_capacity=capacity,
        keep_dp_table=(len(parcels) <= 15),
        compute_exact_tsp_up_to=8,
    )

    report = format_planner_report(result, include_dp_table=True)
    print(report)

    stem = dataset_path.stem
    if save_trace:
        TRACES_DIR.mkdir(parents=True, exist_ok=True)
        trace_file = TRACES_DIR / f"{stem}_trace.txt"
        trace_file.write_text(report, encoding="utf-8")
        print(f"\n[Saved execution trace] -> {trace_file}")

    # Generate route map visualization when graph size is clean to display (<= 30 nodes)
    if graph.num_nodes <= 30:
        png_path = CHARTS_DIR / f"{stem}_route_map.png"
        svg_path = CHARTS_DIR / f"{stem}_route_map.svg"
        render_route_map(
            title=f"Delivery Route Map - {stem}",
            graph=graph,
            route=result.route_plan,
            png_path=png_path,
            svg_path=svg_path,
        )
        print(f"[Saved route map]       -> {png_path} (and .svg)")


def interactive_menu() -> None:
    """Interactive CLI menu suited for live Viva demonstration."""
    ensure_sample_datasets()
    while True:
        print("\n" + "=" * 60)
        print("   MINI-COURIER PLANNER (DAA CAPSTONE - ETCCDA302)")
        print("=" * 60)
        print("  1. Run Small Dataset  (8 parcels, full DP table & Exact TSP check)")
        print("  2. Run Medium Dataset (35 parcels, 18 road nodes)")
        print("  3. Run Large Dataset  (150 parcels, 60 road nodes)")
        print("  4. Run Custom / Unseen JSON Dataset")
        print("  5. Run Phase 4 Benchmark Suite & Generate Runtime Charts")
        print("  0. Exit")
        choice = input("\nSelect an option [0-5]: ").strip()

        if choice == "1":
            run_single_dataset(DATASETS_DIR / "small_courier.json")
        elif choice == "2":
            run_single_dataset(DATASETS_DIR / "medium_courier.json")
        elif choice == "3":
            run_single_dataset(DATASETS_DIR / "large_courier.json")
        elif choice == "4":
            custom = input("Enter path to JSON dataset file: ").strip().strip('"')
            if custom:
                run_single_dataset(Path(custom))
        elif choice == "5":
            print("\nRunning Phase 4 benchmarks and generating PNG/SVG charts...")
            summary = run_benchmark_suite(DATASETS_DIR, CHARTS_DIR, TRACES_DIR)
            print(summary)
        elif choice == "0":
            print("Exiting Mini-Courier Planner.")
            break
        else:
            print("Invalid selection. Please enter 0-5.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Mini-Courier Planner: Sorting, 0/1 Knapsack DP, Dijkstra & TSP Approximation"
    )
    parser.add_argument(
        "--dataset",
        choices=["small", "medium", "large"],
        help="Run one of the built-in sample datasets.",
    )
    parser.add_argument(
        "--input",
        type=str,
        help="Path to an unseen/custom JSON dataset file.",
    )
    parser.add_argument(
        "--sort",
        choices=["merge_sort", "quick_sort", "insertion_sort"],
        default="merge_sort",
        help="Sorting algorithm used for Phase 2 parcel prioritization (default: merge_sort).",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run Phase 4 performance benchmarks and generate runtime charts.",
    )
    parser.add_argument(
        "--generate-datasets",
        action="store_true",
        help="Generate medium and large sample datasets in datasets/.",
    )

    args = parser.parse_args()
    ensure_sample_datasets()

    if args.generate_datasets:
        print("Sample datasets verified/generated in:", DATASETS_DIR)
        if not (args.dataset or args.input or args.benchmark):
            return 0

    if args.dataset:
        run_single_dataset(DATASETS_DIR / f"{args.dataset}_courier.json", sort_algo=args.sort)
        return 0

    if args.input:
        run_single_dataset(Path(args.input), sort_algo=args.sort)
        return 0

    if args.benchmark:
        summary = run_benchmark_suite(DATASETS_DIR, CHARTS_DIR, TRACES_DIR)
        print(summary)
        return 0

    interactive_menu()
    return 0


if __name__ == "__main__":
    sys.exit(main())
