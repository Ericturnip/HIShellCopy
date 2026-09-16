import numpy as np
from astropy.coordinates import SkyCoord

from hishells_pv.experimental.reconstruction.real_data_test import catalog_match, tangent_xy


def test_wcs_fk5_positions_are_transformed_into_catalog_frame():
    origin=SkyCoord(128.,66.,unit='deg',frame='icrs')
    same_point=origin.transform_to('fk5')
    np.testing.assert_allclose(tangent_xy(same_point,origin,3600.),[[0.,0.]],atol=1e-8)


def test_catalog_assignment_does_not_count_two_predictions_as_two_recovered_shells():
    candidate={'center':{'x_kpc':0.,'y_kpc':0.,'velocity_kms':100.},
               'geometry':{'semi_major_kpc':.5}}
    truth={'x_kpc':0.,'y_kpc':0.,'velocity_kms':100.,'radius_kpc':.5,'vexp_kms':10.}
    matches, eligible=catalog_match([candidate,candidate],[truth],.1,2.)
    assert len(matches)==1
    assert np.all(eligible)


def test_wrong_radius_or_velocity_cannot_be_matched_by_position_alone():
    truth={'x_kpc':0.,'y_kpc':0.,'velocity_kms':100.,'radius_kpc':.5,'vexp_kms':10.}
    candidates=[{'center':{'x_kpc':0.,'y_kpc':0.,'velocity_kms':v},
                 'geometry':{'semi_major_kpc':r}} for v,r in [(100.,5.),(140.,.5)]]
    assert catalog_match(candidates,[truth],.1,2.)[0]==[]


def test_geometry_coincidence_without_observing_cuts_is_not_a_recovery():
    candidate={'center':{'x_kpc':0.,'y_kpc':0.,'velocity_kms':100.},'geometry':{'semi_major_kpc':.5}}
    truth={'x_kpc':0.,'y_kpc':0.,'velocity_kms':100.,'radius_kpc':.5,'vexp_kms':10.}
    assert catalog_match([candidate],[truth],.1,2.,candidate_cuts=[{'c1','c2'}],coverage_by_catalog=[{'c3','c4'}])[0]==[]
    assert len(catalog_match([candidate],[truth],.1,2.,candidate_cuts=[{'c1','c2'}],coverage_by_catalog=[{'c1','c2'}])[0])==1
