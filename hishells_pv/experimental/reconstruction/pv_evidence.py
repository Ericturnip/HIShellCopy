"""Extract numerical PV evidence directly from CNN maps; never accepts labels."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import label


def _runs(indices):
    return np.split(indices, np.flatnonzero(np.diff(indices) > 1)+1) if len(indices) else []


def extract_evidence(probability, valid, velocity, xy_kpc, s_kpc, cut_id, *,
                     threshold=.075, min_area=4, first_id=0, max_profile_columns=32):
    """4-connected components and sampled per-column intervals (bin edges).

    Unobserved pixels are masked before segmentation. Profiles preserve multiple
    intervals in a column rather than filling gaps. Returned masks stay outside
    the LLM payload and support independent evaluation.
    """
    probability, valid = np.asarray(probability), np.asarray(valid, bool)
    velocity, xy_kpc, s_kpc = map(np.asarray, (velocity, xy_kpc, s_kpc))
    if probability.ndim != 2 or valid.shape != probability.shape:
        raise ValueError('probability and validity must have the same 2D shape')
    if len(velocity) != probability.shape[0] or xy_kpc.shape != (probability.shape[1], 2) or len(s_kpc) != probability.shape[1]:
        raise ValueError('physical axes do not match probability map')
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError('probabilities must be finite and between zero and one')
    if len(velocity) < 2 or len(s_kpc) < 2 or not all(np.isfinite(a).all() for a in (velocity, xy_kpc, s_kpc)):
        raise ValueError('finite physical axes with at least two samples are required')
    if not (np.all(np.diff(velocity)>0) or np.all(np.diff(velocity)<0)):
        raise ValueError('velocity must be monotonic')
    if not 0 <= threshold <= 1 or min_area < 1 or max_profile_columns < 2:
        raise ValueError('invalid extraction settings')
    dv = float(np.median(np.abs(np.diff(velocity))))
    ds = float(np.median(np.abs(np.diff(s_kpc))))
    ids, count = label((probability >= threshold) & valid)
    detections, masks = [], []
    for index in range(1, count+1):
        mask = ids == index
        rows, cols = np.where(mask)
        if len(rows) < min_area:
            continue
        weights = probability[rows, cols]
        weights_safe = np.maximum(weights, 1e-12)
        unique_cols = np.unique(cols)
        selected = unique_cols[np.unique(np.linspace(0, len(unique_cols)-1,
                                        min(max_profile_columns, len(unique_cols))).round().astype(int))]
        profile = []
        for col in selected:
            runs = []
            for indices in _runs(np.flatnonzero(mask[:, col])):
                adjacent = [int(indices[0])-1, int(indices[-1])+1]
                censored = any(i < 0 or i >= len(velocity) or not valid[i, col] for i in adjacent)
                runs.append({'lo_kms': float(velocity[indices].min()-dv/2),
                             'hi_kms': float(velocity[indices].max()+dv/2),
                             'mean_probability': float(probability[indices, col].mean()),
                             'peak_probability': float(probability[indices, col].max()),
                             'boundary_censored': bool(censored)})
            observed = [[float(velocity[r].min()-dv/2), float(velocity[r].max()+dv/2)]
                        for r in _runs(np.flatnonzero(valid[:, col]))]
            profile.append({'column_index': int(col), 's_kpc': float(s_kpc[col]),
                            'xy_kpc': xy_kpc[col].tolist(), 'valid_velocity_intervals_kms': observed,
                            'velocity_runs': sorted(runs, key=lambda r:r['lo_kms'])})
        flags = []
        if rows.min()==0 or rows.max()==probability.shape[0]-1 or cols.min()==0 or cols.max()==probability.shape[1]-1:
            flags.append('edge_touching')
        if any(r['boundary_censored'] for p in profile for r in p['velocity_runs']):
            flags.append('validity_censored')
        detection = {
            'detection_id': f'd-{first_id+len(detections):06d}', 'cut_id': cut_id,
            'centroid': {'xy_kpc': np.average(xy_kpc[cols], axis=0, weights=weights_safe).tolist(),
                         'velocity_kms': float(np.average(velocity[rows], weights=weights_safe))},
            'extent': {'spatial_kpc': float(s_kpc[cols].max()-s_kpc[cols].min()+ds),
                       'velocity_kms': float(velocity[rows].max()-velocity[rows].min()+dv)},
            'probability': {'mean': float(weights.mean()), 'peak': float(weights.max()), 'sum': float(weights.sum())},
            'area_pixels': int(len(rows)), 'quality_flags': flags,
            'profile_sampling': {'total_component_columns': len(unique_cols),
                                 'sampled_columns': len(selected), 'method': 'uniform_column_subsample'},
            'pv_profile': profile,
        }
        detections.append(detection)
        masks.append(mask)
    return detections, masks


def to_legacy_detection(detection, cut):
    """Minimal measurement adapter for the frozen centroid baseline.

    That baseline reads centroids, extents, and scores. Sky ellipses are omitted
    rather than invented from single PV cuts; it does not read the PV profiles.
    """
    d = detection
    direction = cut['direction_xy']
    angle = float(np.degrees(np.arctan2(direction[1], direction[0])) % 180)
    width = d['extent']['spatial_kpc']
    return {'detection_id': d['detection_id'], 'cut_id': d['cut_id'],
            'cut': {'center_kpc': cut['center_xy_kpc'], 'angle_deg': angle},
            'component': {'centroid_kpc': d['centroid']['xy_kpc'],
                          'velocity_center_kms': d['centroid']['velocity_kms'],
                          'spatial_extent_kpc': width, 'velocity_extent_kms': d['extent']['velocity_kms']},
            'probability': {'mean': d['probability']['mean'], 'peak': d['probability']['peak'],
                            'integrated': d['probability']['sum']}, 'quality_flags': []}
