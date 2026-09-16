from copy import deepcopy

import numpy as np
import pytest
from jsonschema import ValidationError

from hishells_pv.experimental.reconstruction.pv_evidence import extract_evidence
from hishells_pv.experimental.reconstruction.pv_reasoning import (
    build_pv_request, validate_pv_input, validate_pv_output,
)


def payload():
    ds,_=extract_evidence(np.ones((3,2))*.8,np.ones((3,2),bool),np.array([98.,100.,102.]),
                          np.array([[0.,0.],[.1,0.]]),np.array([0.,.1]),'c-00000',min_area=1)
    c={'cut_id':'c-00000','center_xy_kpc':[0.,0.],'direction_xy':[1.,0.],
       'slit_width_kpc':.1,'position_window_kpc':[-.05,.15],'velocity_window_kms':[97.,103.]}
    c2={**c,'cut_id':'c-00001'}
    d2=deepcopy(ds[0]);d2['detection_id']='d-000001';d2['cut_id']='c-00001'
    d3=deepcopy(ds[0]);d3['detection_id']='d-000002'
    return {'schema_version':'2.0.0','study_id':'test','galaxy_id':'g-001',
            'coordinate_frame':'local_tangent_plane_kpc_heliocentric_velocity_kms',
            'resolution':{'beam_fwhm_kpc':[.1,.1],'spatial_bin_kpc':.1,'velocity_bin_kms':2.,
                          'native_velocity_channel_spacing_kms':4.},
            'evidence_policy':{'region_semantics':'thresholded_cnn_filled_region',
                               'probability_threshold':.075,'blind_cuts_only':True,'scope':'all_selected_cuts'},
            'cuts':[c,c2],'detections':[*ds,d2,d3]}


def test_request_is_self_contained_and_has_pv_profiles():
    request=build_pv_request(payload())
    assert request['output_schema']['properties']['shells']['type']=='array'
    assert request['input']['detections'][0]['pv_profile'][0]['velocity_runs'][0]['lo_kms']==97.
    from hishells_pv.experimental.reconstruction.llm import build_reasoning_request
    legacy_entry=build_reasoning_request(payload())
    assert 'output_schema' not in legacy_entry  # preserves public two-field API
    import json
    assert json.loads(legacy_entry['input_json'])['schema_version']=='2.0.0'


def test_local_packet_declares_subset_and_does_not_mutate_full_input():
    from hishells_pv.experimental.reconstruction.export_pv_packet import local_packet
    p=payload()
    subset=local_packet(p,max_detections=2,max_columns=2)
    assert len(subset['detections'])==2
    assert subset['evidence_policy']['scope']=='selected_detection_subset'
    assert len(p['detections'])==3
    assert p['evidence_policy']['scope']=='all_selected_cuts'


def test_real_request_passes_external_schema_and_semantic_validation():
    import json
    from pathlib import Path
    from jsonschema import Draft202012Validator
    root=Path(__file__).parents[1]/'hishells_pv/experimental/reconstruction'
    request=json.loads((root/'examples/real_pv_v2_request.json').read_text())
    schema=json.loads((root/'schemas/input_v2.schema.json').read_text())
    Draft202012Validator(schema).validate(request['input'])
    validate_pv_input(request['input'])


@pytest.mark.parametrize('key', ['shell_id','label','instructions','source_shell_id'])
def test_truth_and_instruction_fields_cannot_be_exported(key):
    p=payload();p['detections'][0][key]='arbitrary text'
    with pytest.raises(ValidationError):
        build_pv_request(p)


def test_nonfinite_and_invalid_profiles_are_rejected():
    p=payload();p['detections'][0]['centroid']['velocity_kms']=float('nan')
    with pytest.raises(ValueError):
        validate_pv_input(p)
    p=payload();p['detections'][0]['pv_profile'][0]['velocity_runs'][0]['hi_kms']=120.
    with pytest.raises(ValueError,match='outside observed'):
        validate_pv_input(p)


def test_multiple_branches_in_one_cut_count_as_one_supporting_cut():
    p=payload()
    result={'schema_version':'2.0.0','study_id':'test','galaxy_id':'g-001','unassigned_detection_ids':[],
            'shells':[{'candidate_id':'candidate-1','member_detection_ids':['d-000000','d-000001','d-000002'],
                       'center':{'x_kpc':0.,'y_kpc':0.,'velocity_kms':100.},'radius_kpc':None,
                       'kinematics':{'expansion_speed_kms':None,'observed_velocity_half_width_kms':3.},
                       'assessment':'cavity_or_unresolved','support':{'member_count':3,'distinct_cut_count':2},
                       'confidence':.4,'evidence':['Expansion not resolved.'],'quality_flags':['kinematics_uncertain']} ]}
    validate_pv_output(result,p)
    result['shells'][0]['support']['distinct_cut_count']=3
    with pytest.raises(ValueError,match='independent-cut'):
        validate_pv_output(result,p)
    result['shells'][0]['support']['distinct_cut_count']=2
    result['unassigned_detection_ids']=['d-000000']
    with pytest.raises(ValueError,match='exactly once'):
        validate_pv_output(result,p)
