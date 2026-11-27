"""
Phase 4: Performance Testing, Scaling Analysis & Chart Generation.

Benchmarks:
1. Sorting Comparison: Merge Sort vs Quick Sort vs Insertion Sort across
   input sizes n in [25, 50, 100, 200, 400].
2. 0/1 Knapsack DP Comparison: Classic 2D DP vs Space-Optimized 1D DP across
   increasing parcel counts & capacities.
3. End-to-End Pipeline Scaling: Sort + Knapsack + Dijkstra + Nearest-Neighbor TSP
   across increasing problem sizes, plus Small vs Medium vs Large datasets.

Exports:
- Formatted text benchmark report (`outputs/traces/benchmark_report.txt`)
- Machine-readable JSON summary (`outputs/traces/benchmark_results.json`)
- High-resolution PNG & SVG charts in `outputs/charts/`
"""

import json
import time
from pathlib import Path
from typing import Dict, List

from src.dataset_io import generate_synthetic_dataset, load_dataset_json
from src.knapsack import knapsack_01_dp, knapsack_01_space_optimized
from src.planner import MiniCourierPlanner
from src.sorting import insertion_sort, merge_sort, quick_sort
from src.visualizer import ascii_bar_chart, render_bar_chart, render_line_chart


def _measure_ms(fn, *args, repeats: int = 3, **kwargs) -> float:
    """Measure median execution time in milliseconds over `repeats` runs."""
    timings: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        timings.append((time.perf_counter() - t0) * 1000.0)
    timings.sort()
    return timings[len(timings) // 2]


def run_benchmark_suite(
    datasets_dir: Path,
    charts_dir: Path,
    traces_dir: Path,
) -> str:
    """Run all Phase 4 benchmarks, save charts/logs, and return formatted summary."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    traces_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sorting scaling benchmark
    sort_sizes = [25, 50, 100, 200, 400]
    sort_series: Dict[str, List[float]] = {
        "Merge Sort": [],
        "Quick Sort": [],
        "Insertion Sort": [],
    }
    sort_comparisons: List[Dict[str, int]] = []

    for n in sort_sizes:
        _, _, parcels, _ = generate_synthetic_dataset(
            name=f"Sort-{n}", num_parcels=n, num_nodes=20, vehicle_capacity=50, seed=100 + n
        )
        key_fn = lambda p: p.sort_key()
        sort_series["Merge Sort"].append(_measure_ms(merge_sort, parcels, key=key_fn))
        sort_series["Quick Sort"].append(_measure_ms(quick_sort, parcels, key=key_fn))
        sort_series["Insertion Sort"].append(_measure_ms(insertion_sort, parcels, key=key_fn))

        _, m_metrics = merge_sort(parcels, key=key_fn)
        _, q_metrics = quick_sort(parcels, key=key_fn)
        _, i_metrics = insertion_sort(parcels, key=key_fn)
        sort_comparisons.append(
            {
                "n": n,
                "merge": m_metrics["comparisons"],
                "quick": q_metrics["comparisons"],
                "insertion": i_metrics["comparisons"],
            }
        )

    render_line_chart(
        title="Sorting Algorithm Runtime Scaling (Parcel Prioritization)",
        x_label="Number of Parcels (n)",
        y_label="Runtime (ms)",
        x_values=sort_sizes,
        series=sort_series,
        png_path=charts_dir / "sorting_comparison.png",
        svg_path=charts_dir / "sorting_comparison.svg",
    )

    # 2. Knapsack 2D DP vs 1D Space-Optimized DP scaling benchmark
    knap_sizes = [25, 50, 100, 150, 200]
    knap_series: Dict[str, List[float]] = {
        "2D DP (Full Table)": [],
        "1D DP (Space-Opt)": [],
    }
    for n in knap_sizes:
        cap = n  # Scale capacity alongside n to observe O(n * W) growth
        _, _, parcels, _ = generate_synthetic_dataset(
            name=f"Knap-{n}", num_parcels=n, num_nodes=15, vehicle_capacity=cap, seed=200 + n
        )
        knap_series["2D DP (Full Table)"].append(
            _measure_ms(knapsack_01_dp, parcels, cap, keep_table=True, repeats=3)
        )
        knap_series["1D DP (Space-Opt)"].append(
            _measure_ms(knapsack_01_space_optimized, parcels, cap, repeats=3)
        )

    render_line_chart(
        title="0/1 Knapsack Scaling: 2D DP vs Space-Optimized 1D DP (W = n)",
        x_label="Parcels & Capacity (n = W)",
        y_label="Runtime (ms)",
        x_values=knap_sizes,
        series=knap_series,
        png_path=charts_dir / "knapsack_scaling.png",
        svg_path=charts_dir / "knapsack_scaling.svg",
    )

    # 3. End-to-End Pipeline scaling across Small / Medium / Large datasets + sweep
    sweep_configs = [
        (10, 8, 20),
        (30, 16, 45),
        (60, 28, 80),
        (100, 42, 110),
        (150, 60, 140),
    ]
    planner = MiniCourierPlanner(sort_algorithm="merge_sort")
    pipeline_x = [cfg[0] for cfg in sweep_configs]
    pipeline_series: Dict[str, List[float]] = {
        "Merge Sort": [],
        "0/1 Knapsack": [],
        "Dijkstra APSP": [],
        "NN-TSP Route": [],
    }

    for n_parcels, n_nodes, cap in sweep_configs:
        ds_name, ds_cap, ds_parcels, ds_graph = generate_synthetic_dataset(
            name=f"Scale-{n_parcels}",
            num_parcels=n_parcels,
            num_nodes=n_nodes,
            vehicle_capacity=cap,
            seed=300 + n_parcels,
        )
        res = planner.plan(
            ds_name, ds_parcels, ds_graph, ds_cap, keep_dp_table=False, compute_exact_tsp_up_to=0
        )
        pipeline_series["Merge Sort"].append(res.packing_plan.sort_time_ms)
        pipeline_series["0/1 Knapsack"].append(res.packing_plan.knapsack_time_ms)
        pipeline_series["Dijkstra APSP"].append(res.route_plan.dijkstra_time_ms)
        pipeline_series["NN-TSP Route"].append(res.route_plan.tsp_time_ms)

    render_line_chart(
        title="End-to-End Pipeline Step Runtime Scaling",
        x_label="Number of Parcels (n)",
        y_label="Runtime (ms)",
        x_values=pipeline_x,
        series=pipeline_series,
        png_path=charts_dir / "pipeline_scaling.png",
        svg_path=charts_dir / "pipeline_scaling.svg",
    )

    # 4. Run on the 3 saved sample datasets (Small, Medium, Large)
    sample_files = [
        ("Small", datasets_dir / "small_courier.json"),
        ("Medium", datasets_dir / "medium_courier.json"),
        ("Large", datasets_dir / "large_courier.json"),
    ]
    dataset_summaries = []
    large_breakdown = None

    for label, path in sample_files:
        if not path.exists():
            continue
        ds_name, cap, parcels, graph = load_dataset_json(path)
        res = planner.plan(
            ds_name,
            parcels,
            graph,
            cap,
            keep_dp_table=(len(parcels) <= 15),
            compute_exact_tsp_up_to=7,
        )
        dataset_summaries.append((label, res, graph))
        if label == "Large":
            large_breakdown = res

    if large_breakdown is not None:
        render_bar_chart(
            title="Large Dataset Step-by-Step Runtime Breakdown",
            y_label="Runtime (ms)",
            categories=["MergeSort", "Knapsack", "Dijkstra", "NN-TSP"],
            values=[
                large_breakdown.packing_plan.sort_time_ms,
                large_breakdown.packing_plan.knapsack_time_ms,
                large_breakdown.route_plan.dijkstra_time_ms,
                large_breakdown.route_plan.tsp_time_ms,
            ],
            png_path=charts_dir / "large_step_breakdown.png",
            svg_path=charts_dir / "large_step_breakdown.svg",
        )

    # Build human-readable benchmark report
    lines: List[str] = []
    lines.append("=" * 80)
    lines.append("PHASE 4: PERFORMANCE TESTING & ALGORITHMIC BENCHMARK REPORT")
    lines.append("=" * 80)

    lines.append("\n1. SORTING BENCHMARK (Median Runtime in ms & Comparison Counts)")
    lines.append(
        f"{'n':<6} {'Merge(ms)':<12} {'Quick(ms)':<12} {'Insert(ms)':<12} "
        f"{'Merge Cmp':<11} {'Quick Cmp':<11} {'Insert Cmp':<11}"
    )
    lines.append("-" * 78)
    for idx, n in enumerate(sort_sizes):
        cmp_row = sort_comparisons[idx]
        lines.append(
            f"{n:<6} "
            f"{sort_series['Merge Sort'][idx]:<12.4f} "
            f"{sort_series['Quick Sort'][idx]:<12.4f} "
            f"{sort_series['Insertion Sort'][idx]:<12.4f} "
            f"{cmp_row['merge']:<11} {cmp_row['quick']:<11} {cmp_row['insertion']:<11}"
        )

    lines.append("\n2. 0/1 KNAPSACK DP BENCHMARK: 2D TABLE vs 1D SPACE-OPTIMIZED")
    lines.append(f"{'n=W':<8} {'2D DP (ms)':<14} {'1D DP (ms)':<14} {'Space Reduction'}")
    lines.append("-" * 58)
    for idx, n in enumerate(knap_sizes):
        lines.append(
            f"{n:<8} {knap_series['2D DP (Full Table)'][idx]:<14.4f} "
            f"{knap_series['1D DP (Space-Opt)'][idx]:<14.4f} "
            f"{n + 1}x fewer cells"
        )

    lines.append("\n3. SAMPLE DATASETS END-TO-END COMPARISON")
    lines.append(
        f"{'Dataset':<10} {'Parcels':<8} {'Nodes':<7} {'Selected':<9} "
        f"{'Route(km)':<11} {'2-Opt(km)':<11} {'Total(ms)':<10}"
    )
    lines.append("-" * 74)
    for label, res, graph in dataset_summaries:
        two_opt_d = res.route_plan.two_opt_distance or res.route_plan.total_distance
        lines.append(
            f"{label:<10} {len(res.packing_plan.sorted_parcels):<8} {graph.num_nodes:<7} "
            f"{len(res.packing_plan.selected_parcels):<9} "
            f"{res.route_plan.total_distance:<11.2f} {two_opt_d:<11.2f} "
            f"{res.total_time_ms:<10.4f}"
        )

    if large_breakdown is not None:
        lines.append(
            ascii_bar_chart(
                "Large Dataset Runtime Breakdown (ASCII Chart)",
                [
                    ("Merge Sort", large_breakdown.packing_plan.sort_time_ms),
                    ("0/1 Knapsack", large_breakdown.packing_plan.knapsack_time_ms),
                    ("Dijkstra APSP", large_breakdown.route_plan.dijkstra_time_ms),
                    ("NN-TSP Route", large_breakdown.route_plan.tsp_time_ms),
                ],
            )
        )

    lines.append("\nGenerated Charts (PNG & SVG):")
    for fname in [
        "sorting_comparison.png",
        "knapsack_scaling.png",
        "pipeline_scaling.png",
        "large_step_breakdown.png",
    ]:
        lines.append(f"  - outputs/charts/{fname}")

    report_text = "\n".join(lines)
    (traces_dir / "benchmark_report.txt").write_text(report_text, encoding="utf-8")

    json_payload = {
        "sorting": {"sizes": sort_sizes, "runtimes_ms": sort_series, "comparisons": sort_comparisons},
        "knapsack": {"sizes": knap_sizes, "runtimes_ms": knap_series},
        "pipeline_sweep": {"sizes": pipeline_x, "runtimes_ms": pipeline_series},
    }
    (traces_dir / "benchmark_results.json").write_text(
        json.dumps(json_payload, indent=2), encoding="utf-8"
    )
    return report_text
