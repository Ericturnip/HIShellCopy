"""Experimental cached scheduler; production reconstruction stays unchanged.

Run with --cache PREDICTIONS --output NEW_RESULTS_DIRECTORY.
Only this runner replaces the in-process scheduling function.
"""
import heapq

from hishells_pv.experimental.reconstruction.deterministic import _can_merge, _pair_key


def cached_clusters(detections, relationships, *, minimum_pair_score):
    scores = {
        _pair_key(str(r['source_detection_id']), str(r['target_detection_id'])):
        float(r['compatibility_score']) if r['geometrically_compatible'] else 0.
        for r in relationships
    }
    active = {i: [item] for i, item in enumerate(sorted(detections))}
    heap = []

    def offer(i, j):
        left, right = active[i], active[j]
        # Preserve reference summation order, including floating-point ties.
        if tuple(left) > tuple(right):
            left, right = right, left
        allowed, mean = _can_merge(left, right, detections, scores, minimum_pair_score)
        if allowed:
            heapq.heappush(heap, (-mean, tuple(sorted(left + right)), i, j))

    for i in active:
        for j in active:
            if i < j:
                offer(i, j)
    next_id = len(active)
    while heap:
        _, merged, i, j = heapq.heappop(heap)
        if i not in active or j not in active:
            continue
        del active[i]
        del active[j]
        active[next_id] = list(merged)
        for other in active:
            if other != next_id:
                offer(other, next_id)
        next_id += 1
    return sorted(active.values(), key=tuple)


if __name__ == '__main__':
    from hishells_pv.experimental.reconstruction import deterministic, real_data_test
    deterministic._complete_link_clusters = cached_clusters
    real_data_test.main()
