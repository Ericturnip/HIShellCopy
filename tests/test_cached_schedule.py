"""Changing merge priority, tie order, or same-cut gates must fail these checks."""
from itertools import combinations

import numpy as np
import pytest

from hishells_pv.experimental.reconstruction.recipes.cached_schedule import cached_clusters
from hishells_pv.experimental.reconstruction.deterministic import _complete_link_clusters


@pytest.mark.parametrize('seed', range(80))
def test_cached_schedule_equals_reference_including_ties_and_cut_conflicts(seed):
    rng = np.random.default_rng(seed)
    size = seed % 35
    detections = {f'd-{i:03d}': {'cut_id': f'c-{rng.integers(0, 10)}'} for i in range(size)}
    relationships = [
        {'source_detection_id': a, 'target_detection_id': b,
         'geometrically_compatible': bool(rng.random() > .12),
         'compatibility_score': float(rng.choice([.1, .55, .6, .7, .8, .9, 1.]))}
        for a, b in combinations(detections, 2)
    ]
    kwargs = {'minimum_pair_score': .55}
    assert cached_clusters(detections, relationships, **kwargs) == _complete_link_clusters(detections, relationships, **kwargs)
