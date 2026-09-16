"""Export a compact real PV reasoning packet without consulting the catalog.

Selection is a local neighborhood of the highest mean-probability detection.
It is an illustrative input, not a representative or truth-selected benchmark.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from .pv_reasoning import build_pv_request, validate_pv_input


def local_packet(payload, *, max_detections=8, max_columns=12):
    validate_pv_input(payload)
    if max_detections < 1 or max_columns < 2:
        raise ValueError('positive detection limit and at least two columns required')
    if not payload['detections']:
        raise ValueError('no detections to export')
    seed = max(payload['detections'], key=lambda d:(d['probability']['mean'],d['detection_id']))
    center = np.array(seed['centroid']['xy_kpc'])
    def distance(d):
        spatial = np.linalg.norm(np.asarray(d['centroid']['xy_kpc'])-center)/.6
        velocity = abs(d['centroid']['velocity_kms']-seed['centroid']['velocity_kms'])/30.
        return spatial**2+velocity**2, d['detection_id']
    chosen = sorted(payload['detections'],key=distance)[:max_detections]
    packet = deepcopy(payload)
    packet['evidence_policy']['scope'] = 'selected_detection_subset'
    packet['detections'] = deepcopy(sorted(chosen,key=lambda d:d['detection_id']))
    selected_cuts = {d['cut_id'] for d in chosen}
    packet['cuts'] = [c for c in packet['cuts'] if c['cut_id'] in selected_cuts]
    for d in packet['detections']:
        profile=d['pv_profile']
        indices=np.unique(np.linspace(0,len(profile)-1,min(len(profile),max_columns)).round().astype(int))
        d['pv_profile']=[profile[i] for i in indices]
        d['profile_sampling']['sampled_columns']=len(indices)
    # Compact display only; keep precision much finer than the observation bins.
    def rounded(value):
        if isinstance(value,float): return round(value,6)
        if isinstance(value,list): return [rounded(v) for v in value]
        if isinstance(value,dict): return {k:rounded(v) for k,v in value.items()}
        return value
    packet=rounded(packet)
    validate_pv_input(packet)
    return packet


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    packet=local_packet(json.loads(args.evidence.read_text()))
    request=build_pv_request(packet)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:
        json.dump(request,f,indent=2,allow_nan=False)
    print(json.dumps({'detections':len(packet['detections']),'cuts':len(packet['cuts']),
                      'bytes':args.output.stat().st_size,'output':str(args.output)}))


if __name__=='__main__':
    main()
