"""
Phase 2 (Part A): Sorting Algorithms for Parcel Prioritization.

Implements comparison-based sorting algorithms from scratch:
- Merge Sort (O(n log n) worst-case, stable) -> Primary algorithm for parcel prioritization
- Quick Sort (O(n log n) average, O(n^2) worst-case, in-place partition) -> Benchmarked alternative
- Insertion Sort (O(n^2) worst-case, O(n) best-case, stable) -> Baseline comparison

Each function returns (sorted_items, metrics_dict) so runtime and comparison
counts can be directly analyzed in Phase 4 and explained during Viva.
"""

from typing import Callable, Dict, List, Optional, Tuple, TypeVar

T = TypeVar("T")


def _default_key(item: T) -> T:
    return item


def merge_sort(
    items: List[T],
    key: Optional[Callable[[T], object]] = None,
) -> Tuple[List[T], Dict[str, int]]:
    """
    Stable Divide-and-Conquer Merge Sort.

    Time Complexity:  O(n log n) in best, average, and worst cases.
    Space Complexity: O(n) auxiliary space for temporary subarrays.
    Stability:        Yes (preserves relative order on equal keys via <=).
    """
    key_fn = key or _default_key
    metrics = {"comparisons": 0, "merges": 0}

    def _merge(left: List[Tuple[object, T]], right: List[Tuple[object, T]]) -> List[Tuple[object, T]]:
        merged: List[Tuple[object, T]] = []
        i = 0
        j = 0
        while i < len(left) and j < len(right):
            metrics["comparisons"] += 1
            if left[i][0] <= right[j][0]:  # <= preserves stability
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])
                j += 1
        if i < len(left):
            merged.extend(left[i:])
        if j < len(right):
            merged.extend(right[j:])
        metrics["merges"] += 1
        return merged

    def _sort(arr: List[Tuple[object, T]]) -> List[Tuple[object, T]]:
        if len(arr) <= 1:
            return arr
        mid = len(arr) // 2
        left_sorted = _sort(arr[:mid])
        right_sorted = _sort(arr[mid:])
        return _merge(left_sorted, right_sorted)

    decorated = [(key_fn(x), x) for x in items]
    sorted_decorated = _sort(decorated)
    return [pair[1] for pair in sorted_decorated], metrics


def quick_sort(
    items: List[T],
    key: Optional[Callable[[T], object]] = None,
) -> Tuple[List[T], Dict[str, int]]:
    """
    Divide-and-Conquer Quick Sort using median-of-three pivot selection
    to avoid worst-case O(n^2) behavior on already-sorted courier datasets.

    Time Complexity:  O(n log n) average, O(n^2) worst-case.
    Space Complexity: O(log n) average recursion stack (plus O(n) for key cache).
    Stability:        Not stable.
    """
    key_fn = key or _default_key
    metrics = {"comparisons": 0, "swaps": 0}
    arr = [(key_fn(x), x) for x in items]

    def _median_of_three(low: int, high: int) -> int:
        mid = (low + high) // 2
        # Sort low, mid, high keys to pick median as pivot
        metrics["comparisons"] += 1
        if arr[low][0] > arr[mid][0]:
            arr[low], arr[mid] = arr[mid], arr[low]
            metrics["swaps"] += 1
        metrics["comparisons"] += 1
        if arr[low][0] > arr[high][0]:
            arr[low], arr[high] = arr[high], arr[low]
            metrics["swaps"] += 1
        metrics["comparisons"] += 1
        if arr[mid][0] > arr[high][0]:
            arr[mid], arr[high] = arr[high], arr[mid]
            metrics["swaps"] += 1
        return mid

    def _partition(low: int, high: int) -> int:
        pivot_idx = _median_of_three(low, high)
        arr[pivot_idx], arr[high] = arr[high], arr[pivot_idx]
        metrics["swaps"] += 1
        pivot_key = arr[high][0]

        i = low - 1
        for j in range(low, high):
            metrics["comparisons"] += 1
            if arr[j][0] <= pivot_key:
                i += 1
                if i != j:
                    arr[i], arr[j] = arr[j], arr[i]
                    metrics["swaps"] += 1
        arr[i + 1], arr[high] = arr[high], arr[i + 1]
        metrics["swaps"] += 1
        return i + 1

    # Explicit iterative stack avoids Python's recursion limit on large inputs
    if len(arr) > 1:
        stack: List[Tuple[int, int]] = [(0, len(arr) - 1)]
        while stack:
            low, high = stack.pop()
            if low < high:
                p = _partition(low, high)
                # Push larger partition first so smaller is processed sooner
                if p - 1 - low > high - (p + 1):
                    stack.append((low, p - 1))
                    stack.append((p + 1, high))
                else:
                    stack.append((p + 1, high))
                    stack.append((low, p - 1))

    return [pair[1] for pair in arr], metrics


def insertion_sort(
    items: List[T],
    key: Optional[Callable[[T], object]] = None,
) -> Tuple[List[T], Dict[str, int]]:
    """
    Incremental Insertion Sort (baseline for small-n / nearly-sorted comparison).

    Time Complexity:  O(n) best-case (sorted), O(n^2) average and worst-case.
    Space Complexity: O(1) auxiliary beyond key cache.
    Stability:        Yes.
    """
    key_fn = key or _default_key
    metrics = {"comparisons": 0, "shifts": 0}
    arr = [(key_fn(x), x) for x in items]

    for i in range(1, len(arr)):
        current = arr[i]
        j = i - 1
        while j >= 0:
            metrics["comparisons"] += 1
            if arr[j][0] > current[0]:
                arr[j + 1] = arr[j]
                metrics["shifts"] += 1
                j -= 1
            else:
                break
        arr[j + 1] = current

    return [pair[1] for pair in arr], metrics
