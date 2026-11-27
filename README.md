# Mini-Courier Planner — DAA Capstone Project

**Course:** Design & Analysis of Algorithms (`ETCCDA302`)  
**Programme:** B.Tech CSE & Specializations — K.R. Mangalam University  
**Faculty:** Dr. Ruchika Bhakhar  

An integrated Python application simulating an intelligent courier planning system using **Sorting**, **0/1 Knapsack Dynamic Programming**, **Dijkstra's Shortest-Path Algorithm**, and **Nearest-Neighbor TSP Approximation (+ 2-Opt optimization)**, with zero external library dependencies.

---

## Project Structure

```text
c:\DAA capstone project\
├── main.py                         # CLI & interactive Viva demonstration menu
├── src/
│   ├── models.py                   # Parcel, DeliveryGraph, PackingPlan, RoutePlan models
│   ├── sorting.py                  # Merge Sort, Quick Sort, Insertion Sort (with metrics)
│   ├── knapsack.py                 # 0/1 Knapsack 2D DP (with table & backtracking) + 1D DP
│   ├── graph_routing.py            # Dijkstra (heapq), APSP matrix, NN-TSP, 2-Opt, Exact TSP
│   ├── planner.py                  # End-to-end MiniCourierPlanner pipeline & reporting
│   ├── dataset_io.py               # JSON dataset loader/saver & synthetic graph generator
│   ├── benchmark.py                # Phase 4 scaling benchmarks & PNG/SVG chart generation
│   └── visualizer.py               # Zero-dependency PNG, SVG & ASCII chart/map renderer
├── datasets/
│   ├── small_courier.json          # 8 parcels, 6 nodes, capacity 15 (Viva-traceable)
│   ├── medium_courier.json         # 35 parcels, 18 nodes, capacity 45
│   └── large_courier.json          # 150 parcels, 60 nodes, capacity 120
├── tests/
│   └── test_algorithms.py          # 10 unit & integration tests (unittest)
├── outputs/
│   ├── charts/                     # Generated PNG & SVG runtime charts and route maps
│   └── traces/                     # Saved execution traces and benchmark reports
└── docs/
    ├── PHASE1_DESIGN.md            # Phase 1: Problem formulation, schemas & algorithm design
    ├── FINAL_REPORT.md             # Phase 5: Complete experimental report & analysis
    └── VIVA_GUIDE.md               # Dry-run trace, complexity summary & Viva Q&A
```

---

## Execution Steps

Requires **Python 3.10+** (verified on Python 3.13.7; uses Python standard library only—no `pip install` needed).

1. **Run the interactive demonstration menu:**
   ```powershell
   python main.py
   ```
2. **Run a specific dataset directly:**
   ```powershell
   python main.py --dataset small
   python main.py --dataset medium
   python main.py --dataset large
   ```
3. **Run an unseen / custom dataset:**
   ```powershell
   python main.py --input path/to/custom_dataset.json
   ```
4. **Compare sorting algorithms via CLI:**
   ```powershell
   python main.py --dataset small --sort quick_sort
   ```
5. **Run Phase 4 benchmarks & generate PNG/SVG runtime charts:**
   ```powershell
   python main.py --benchmark
   ```
6. **Run the unit & correctness test suite:**
   ```powershell
   python -m unittest discover -s tests -v
   ```

---

## Documentation & Artifacts

- **Phase 1 Design:** [PHASE1_DESIGN.md](file:///c:/DAA%20capstone%20project/docs/PHASE1_DESIGN.md)
- **Phase 5 Final Report:** [FINAL_REPORT.md](file:///c:/DAA%20capstone%20project/docs/FINAL_REPORT.md)
- **Viva Preparation & Trace Guide:** [VIVA_GUIDE.md](file:///c:/DAA%20capstone%20project/docs/VIVA_GUIDE.md)
- **Benchmark Report:** [benchmark_report.txt](file:///c:/DAA%20capstone%20project/outputs/traces/benchmark_report.txt)
- **Small Trace Output:** [small_courier_trace.txt](file:///c:/DAA%20capstone%20project/outputs/traces/small_courier_trace.txt)
