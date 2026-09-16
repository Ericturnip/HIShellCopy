import numpy as np
import pytest

from hishells_pv.experimental.reconstruction.pv_evidence import extract_evidence


def test_profiles_keep_velocity_gaps_and_drop_invalid_pixels():
    probability = np.array([[.9, .9, 0.], [.9, 0., 0.], [.9, .9, 0.], [0., 0., .99]])
    valid = np.ones_like(probability, dtype=bool)
    valid[3, 2] = False
    detections, _ = extract_evidence(probability, valid, np.array([0., 2., 4., 6.]),
                                    np.array([[0., 0.], [.1, 0.], [.2, 0.]]),
                                    np.array([0., .1, .2]), 'c-00000', threshold=.5, min_area=1)
    assert len(detections) == 1
    d = detections[0]
    assert d['area_pixels'] == 5
    assert d['pv_profile'][1]['velocity_runs'][0]['lo_kms'] == -1.
    assert d['pv_profile'][1]['velocity_runs'][1]['hi_kms'] == 5.
    assert len(d['pv_profile'][1]['velocity_runs']) == 2
    assert d['centroid']['velocity_kms'] == pytest.approx(2.)


def test_descending_velocity_axis_preserves_physical_run_bounds():
    ds, _ = extract_evidence(np.ones((3, 2)), np.ones((3, 2), bool),
                            np.array([6., 4., 2.]), np.array([[0., 0.], [.1, 0.]]),
                            np.array([0., .1]), 'c-00000', min_area=1)
    run = ds[0]['pv_profile'][0]['velocity_runs'][0]
    assert (run['lo_kms'], run['hi_kms']) == (1., 7.)


def test_evidence_does_not_invent_components_for_empty_probability_map():
    ds, _ = extract_evidence(np.zeros((3, 2)), np.ones((3, 2), bool),
                            np.arange(3.), np.array([[0., 0.], [.1, 0.]]),
                            np.array([0., .1]), 'c-00000')
    assert ds == []
