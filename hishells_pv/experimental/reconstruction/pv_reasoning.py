"""Strict v2 PV reasoning contract and self-contained JSON request, no provider.

Schema dictionaries are the canonical schemas and are included verbatim in
the exported request. V1 remains available for reproducing earlier experiments.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator


def _obj(properties):
    return {'type': 'object', 'additionalProperties': False,
            'required': list(properties), 'properties': properties}


def _arr(items, minimum=0):
    return {'type': 'array', 'items': items, 'minItems': minimum}


NUMBER = {'type': 'number'}
POSITIVE = {'type': 'number', 'exclusiveMinimum': 0}
PROB = {'type': 'number', 'minimum': 0, 'maximum': 1}
COUNT = {'type': 'integer', 'minimum': 0}
PAIR = {'type': 'array', 'items': NUMBER, 'minItems': 2, 'maxItems': 2}
ID = {'type': 'string', 'pattern': '^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$'}
DID = {'type': 'string', 'pattern': '^d-[0-9]{6}$'}
CID = {'type': 'string', 'pattern': '^c-[0-9]{5}$'}
FLAGS = _arr({'enum': ['edge_touching', 'validity_censored']})

INPUT_SCHEMA = {'$schema': 'https://json-schema.org/draft/2020-12/schema', **_obj({
    'schema_version': {'const': '2.0.0'}, 'study_id': ID, 'galaxy_id': ID,
    'coordinate_frame': {'const': 'local_tangent_plane_kpc_heliocentric_velocity_kms'},
    'resolution': _obj({'beam_fwhm_kpc': PAIR, 'spatial_bin_kpc': POSITIVE, 'velocity_bin_kms': POSITIVE,
                        'native_velocity_channel_spacing_kms': POSITIVE}),
    'evidence_policy': _obj({'region_semantics': {'const': 'thresholded_cnn_filled_region'},
                             'probability_threshold': PROB, 'blind_cuts_only': {'const': True},
                             'scope': {'enum': ['all_selected_cuts', 'selected_detection_subset']}}),
    'cuts': _arr(_obj({'cut_id': CID, 'center_xy_kpc': PAIR, 'direction_xy': PAIR,
                      'slit_width_kpc': POSITIVE, 'position_window_kpc': PAIR,
                      'velocity_window_kms': PAIR}), 1),
    'detections': _arr(_obj({
        'detection_id': DID, 'cut_id': CID,
        'centroid': _obj({'xy_kpc': PAIR, 'velocity_kms': NUMBER}),
        'extent': _obj({'spatial_kpc': POSITIVE, 'velocity_kms': POSITIVE}),
        'probability': _obj({'mean': PROB, 'peak': PROB, 'sum': {'type': 'number', 'minimum': 0}}),
        'area_pixels': {'type': 'integer', 'minimum': 1}, 'quality_flags': FLAGS,
        'profile_sampling': _obj({'total_component_columns': {'type': 'integer', 'minimum': 1},
                                  'sampled_columns': {'type': 'integer', 'minimum': 1},
                                  'method': {'const': 'uniform_column_subsample'}}),
        'pv_profile': _arr(_obj({
            'column_index': COUNT, 's_kpc': NUMBER, 'xy_kpc': PAIR,
            'valid_velocity_intervals_kms': _arr(PAIR, 1),
            'velocity_runs': _arr(_obj({'lo_kms': NUMBER, 'hi_kms': NUMBER,
                                        'mean_probability': PROB, 'peak_probability': PROB,
                                        'boundary_censored': {'type': 'boolean'}}), 1),
        }), 1),
    })),
})}

NULLABLE_POSITIVE = {'anyOf': [POSITIVE, {'type': 'null'}]}
OUTPUT_SCHEMA = {'$schema': 'https://json-schema.org/draft/2020-12/schema', **_obj({
    'schema_version': {'const': '2.0.0'}, 'study_id': ID, 'galaxy_id': ID,
    'shells': _arr(_obj({
        'candidate_id': ID, 'member_detection_ids': {**_arr(DID, 2), 'uniqueItems': True},
        'center': _obj({'x_kpc': NUMBER, 'y_kpc': NUMBER, 'velocity_kms': NUMBER}),
        'radius_kpc': NULLABLE_POSITIVE,
        'kinematics': _obj({'expansion_speed_kms': NULLABLE_POSITIVE,
                            'observed_velocity_half_width_kms': NULLABLE_POSITIVE}),
        'assessment': {'enum': ['expanding_shell_supported', 'cavity_or_unresolved', 'insufficient_evidence']},
        'support': _obj({'member_count': {'type': 'integer', 'minimum': 2},
                         'distinct_cut_count': {'type': 'integer', 'minimum': 2}}),
        'confidence': PROB,
        'evidence': {**_arr({'type': 'string', 'maxLength': 300}, 1), 'maxItems': 8},
        'quality_flags': {**_arr({'enum': ['geometry_uncertain', 'kinematics_uncertain', 'correlated_cuts',
                                          'incomplete_branch', 'possible_merge', 'possible_fragment',
                                          'validity_censored', 'threshold_sensitive']}), 'uniqueItems': True},
    })),
    'unassigned_detection_ids': {**_arr(DID), 'uniqueItems': True},
})}


def _validate(payload, schema):
    # jsonschema alone accepts NaN as a Python number; forbid non-JSON values.
    json.dumps(payload, allow_nan=False)
    Draft202012Validator(schema).validate(payload)


def validate_pv_input(payload):
    _validate(payload, INPUT_SCHEMA)
    cuts = {c['cut_id']: c for c in payload['cuts']}
    if len(cuts) != len(payload['cuts']):
        raise ValueError('duplicate cut IDs')
    if any(b <= 0 for b in payload['resolution']['beam_fwhm_kpc']):
        raise ValueError('beam widths must be positive')
    for c in cuts.values():
        if not np.isclose(np.linalg.norm(c['direction_xy']), 1., atol=1e-5):
            raise ValueError('cut direction must be a unit vector')
        for key in ('position_window_kpc', 'velocity_window_kms'):
            if c[key][0] >= c[key][1]:
                raise ValueError('invalid cut window')
    ids = set()
    for d in payload['detections']:
        if d['detection_id'] in ids or d['cut_id'] not in cuts:
            raise ValueError('duplicate detection or unknown cut')
        ids.add(d['detection_id'])
        if d['probability']['mean'] > d['probability']['peak'] + 1e-7:
            raise ValueError('mean exceeds peak')
        profile = d['pv_profile']
        sampling = d['profile_sampling']
        columns = [p['column_index'] for p in profile]
        if sorted(set(columns)) != columns or sampling['sampled_columns'] != len(profile) or sampling['total_component_columns'] < len(profile):
            raise ValueError('invalid profile sampling')
        for p in profile:
            intervals = p['valid_velocity_intervals_kms']
            if any(lo >= hi for lo,hi in intervals):
                raise ValueError('invalid observed velocity interval')
            previous_hi = -np.inf
            for run in p['velocity_runs']:
                lo, hi = run['lo_kms'], run['hi_kms']
                if lo >= hi or lo < previous_hi:
                    raise ValueError('invalid or overlapping velocity runs')
                previous_hi = hi
                if not any(lo >= a-1e-5 and hi <= b+1e-5 for a,b in intervals):
                    raise ValueError('run lies outside observed velocity coverage')
                if run['mean_probability'] > run['peak_probability'] + 1e-7:
                    raise ValueError('run mean exceeds peak')


def validate_pv_output(output, payload):
    validate_pv_input(payload)
    _validate(output, OUTPUT_SCHEMA)
    if any(output[k] != payload[k] for k in ('study_id', 'galaxy_id')):
        raise ValueError('output provenance mismatch')
    ids = {d['detection_id']: d['cut_id'] for d in payload['detections']}
    assigned = list(output['unassigned_detection_ids'])
    candidates = set()
    for shell in output['shells']:
        members = shell['member_detection_ids']
        if shell['candidate_id'] in candidates:
            raise ValueError('duplicate candidate ID')
        candidates.add(shell['candidate_id'])
        if any(m not in ids for m in members):
            raise ValueError('unknown member detection')
        count = len({ids[m] for m in members})
        # Several components from one cut can be branches of one shell. They
        # count as ONE supporting cut, never as independent corroboration.
        if count < 2 or count != shell['support']['distinct_cut_count'] or len(members) != shell['support']['member_count']:
            raise ValueError('incorrect independent-cut support')
        if shell['assessment'] == 'expanding_shell_supported' and (shell['radius_kpc'] is None or shell['kinematics']['expansion_speed_kms'] is None):
            raise ValueError('supported expansion needs radius and speed')
        assigned.extend(members)
    if len(assigned) != len(set(assigned)) or set(assigned) != set(ids):
        raise ValueError('each detection must be accounted for exactly once')


def build_pv_request(payload):
    """Return a complete copyable JSON request with no catalog/graph decisions."""
    validate_pv_input(payload)
    return {'instructions': (Path(__file__).parent/'prompts/reconstruct_v2.txt').read_text().strip(),
            'output_schema': OUTPUT_SCHEMA, 'input': payload}
