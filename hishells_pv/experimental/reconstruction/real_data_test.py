"""Frozen deterministic benchmark on cached blind-cut CNN predictions.

Catalog matching is evaluation only and occurs after reconstruction. Outputs
include physical evidence, catalog matches, observability, and an LLM packet.
No thresholds are optimized by this runner.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy.optimize import linear_sum_assignment

from hishells_pv.catalog.bagetakos import load_bagetakos_table7
from hishells_pv.infer.postprocess import _true_beam_from_fits
from .deterministic import ReconstructionConfig, reconstruct_shells
from .expansion_diagnostic import fit_surface, surface_residual
from .pv_evidence import extract_evidence, to_legacy_detection
from .pv_reasoning import build_pv_request, validate_pv_input


def tangent_xy(sky, origin, distance_kpc):
    # Transform into the offset frame directly. SkyCoord.transform_to(ICRS)
    # retains an FK5 equinox as an extra attribute and spherical_offsets_to then
    # rejects two otherwise matching ICRS frames.
    offset = sky.transform_to(origin.skyoffset_frame())
    lon, lat = offset.lon, offset.lat
    return np.column_stack((np.atleast_1d(lon.to_value(u.rad)), np.atleast_1d(lat.to_value(u.rad))))*distance_kpc


def catalog_match(candidates, catalog, beam_kpc, velocity_bin_kms, *, candidate_cuts=None, coverage_by_catalog=None):
    """One-to-one maximum-cardinality gate matching, then smallest normalized cost.

    Gates: center separation <= max(catalog major radius, beam major FWHM),
    radius ratio in [0.5,2], delta-v <= max(catalog vexp, two model channels).
    When supplied, require at least two candidate-member cuts to intersect valid
    data in that catalog shell's projected envelope. This prevents a plausible
    center coincidence from counting as a recovery of an unobserved shell.
    """
    if (candidate_cuts is None) != (coverage_by_catalog is None):
        raise ValueError('both candidate and catalog cut support must be provided')
    n, m = len(candidates), len(catalog)
    eligible = np.zeros((n, m), bool)
    costs = np.zeros((n, m))
    for i, candidate in enumerate(candidates):
        c = candidate['center']
        for j, truth in enumerate(catalog):
            dr = float(np.hypot(c['x_kpc']-truth['x_kpc'], c['y_kpc']-truth['y_kpc']))
            dv = abs(c['velocity_kms']-truth['velocity_kms'])
            radius_ratio = candidate['geometry']['semi_major_kpc']/truth['radius_kpc']
            spatial_gate = max(truth['radius_kpc'], beam_kpc)
            velocity_gate = max(truth['vexp_kms'] or 0., 2*velocity_bin_kms)
            eligible[i, j] = dr <= spatial_gate and dv <= velocity_gate and .5 <= radius_ratio <= 2.
            if candidate_cuts is not None:
                eligible[i,j] &= len(set(candidate_cuts[i]) & set(coverage_by_catalog[j])) >= 2
            costs[i, j] = dr/spatial_gate + dv/velocity_gate
    matches = []
    if n and m:
        # Each eligible score dominates the total secondary scores, so no valid
        # match can be sacrificed for a smaller distance in another assignment.
        scores = eligible*(3*(min(n,m)+1)-costs)
        ii, jj = linear_sum_assignment(scores, maximize=True)
        matches = [(int(i), int(j)) for i,j in zip(ii,jj) if eligible[i,j]]
    return matches, eligible


def _metric_counts(n_pred, n_truth, n_match):
    p = n_match/n_pred if n_pred else 0.
    r = n_match/n_truth if n_truth else 0.
    return {'tp': n_match, 'unmatched_candidates': n_pred-n_match, 'missed_catalog_shells': n_truth-n_match,
            'catalog_precision': p, 'catalog_recall': r, 'catalog_f1': 2*p*r/(p+r) if p+r else 0.}


def _catalog_records(table, origin, distance_kpc):
    sky = SkyCoord(table.ra_deg.to_numpy()*u.deg, table.dec_deg.to_numpy()*u.deg, frame='icrs')
    xy = tangent_xy(sky, origin, distance_kpc)
    records = []
    for (_, row), point in zip(table.iterrows(), xy):
        if not np.isfinite(row.d_pc) or row.d_pc <= 0 or not np.isfinite(row.vel_center_kms):
            continue
        records.append({'catalog_id': int(row.shell_id), 'type': int(row.shell_type),
                        'x_kpc': float(point[0]), 'y_kpc': float(point[1]),
                        'velocity_kms': float(row.vel_center_kms), 'radius_kpc': float(row.d_pc)/2000,
                        'axis_ratio': float(row.axis_ratio), 'pa_deg': float(row.pa_deg) if np.isfinite(row.pa_deg) else 0.,
                        'vexp_kms': float(row.vexp_kms) if np.isfinite(row.vexp_kms) else None})
    return records


def _covered_cuts(catalog, observations):
    counts, cnn_contacts = [], []
    for shell in catalog:
        covered = []
        contacts = []
        theta = np.radians(shell['pa_deg'])
        for index, (xy, velocity, valid, probability) in enumerate(observations):
            dx, dy = xy[:, 0]-shell['x_kpc'], xy[:, 1]-shell['y_kpc']
            a, b = shell['radius_kpc'], shell['radius_kpc']*shell['axis_ratio']
            rho2 = ((dx*np.sin(theta)+dy*np.cos(theta))/a)**2 + ((dx*np.cos(theta)-dy*np.sin(theta))/b)**2
            half = np.full_like(rho2, 10.) if shell['type']==1 else (shell['vexp_kms'] or 0.)*np.sqrt(np.maximum(0.,1-rho2))
            envelope = (rho2[None,:] <= 1) & (np.abs(velocity[:,None]-shell['velocity_kms']) <= half[None,:])
            if np.any(envelope & valid):
                covered.append(f'c-{index:05d}')
            if np.any(envelope & valid & (probability >= .075)):
                contacts.append(f'c-{index:05d}')
        counts.append(covered)
        cnn_contacts.append(contacts)
    return counts, cnn_contacts


def _expansion_checks(shells, detections):
    by_id = {d['detection_id']: d for d in detections}
    results = []
    for shell in shells:
        points, cuts = [], []
        for member in shell['member_detection_ids']:
            d = by_id[member]
            for p in d['pv_profile']:
                for interval in p['velocity_runs']:
                    if interval['boundary_censored']:
                        continue
                    for v in (interval['lo_kms'], interval['hi_kms']):
                        points.append([*p['xy_kpc'], v]); cuts.append(d['cut_id'])
        result = {'candidate_id': shell['candidate_id'], 'status': 'insufficient_support',
                  'note': 'diagnostic filled-region boundaries; no change to candidate acceptance'}
        if len(set(cuts)) >= 3:
            heldout = sorted(set(cuts))[-1]
            train = np.asarray([p for p,c in zip(points,cuts) if c != heldout])
            test = np.asarray([p for p,c in zip(points,cuts) if c == heldout])
            try:
                model = fit_surface(train)
                result.update(status='fit', model=model, heldout_cut=heldout,
                              heldout_residual=surface_residual(test, model))
            except ValueError as exc:
                result.update(status='invalid_fit', reason=str(exc))
        results.append(result)
    return results


def evaluate_galaxy(rows, cache, catalog_path, galaxy_id, directory):
    initial = json.loads(Path(rows[0]['metadata_path']).read_text())
    header = fits.getheader(initial['source_cube_path'])
    if 'HEL' not in header.get('CTYPE3', ''):
        raise ValueError('this runner requires confirmed heliocentric velocity metadata')
    celestial = WCS(header).celestial
    origin = SkyCoord(*celestial.wcs.crval, unit='deg', frame='icrs')
    distance_kpc = initial['adopted_distance_mpc']*1000
    beam = _true_beam_from_fits(initial['source_cube_path'])
    if beam is None:
        raise ValueError('beam unavailable; cannot evaluate with an invented resolution')
    beam_kpc = [float(np.radians(beam[key])*distance_kpc) for key in ('bmaj_deg','bmin_deg')]
    cuts, detections, legacy, observations = [], [], [], []
    raw_positive, invalid_positive = 0, 0
    started = perf_counter()
    for i, row in enumerate(rows):
        meta = json.loads(Path(row['metadata_path']).read_text())
        if meta.get('source') != 'deployment_grid_standardized':
            raise ValueError('catalog-guided cut reached blind runner')
        pix = np.asarray(meta['posxy_pix'])
        xy = tangent_xy(celestial.pixel_to_world(pix[:,0],pix[:,1]), origin, distance_kpc)
        center_pix = meta['pv_cut_center_pix']
        center = tangent_xy(celestial.pixel_to_world(*center_pix), origin, distance_kpc)[0]
        direction = xy[-1]-xy[0]; direction /= np.linalg.norm(direction)
        s = (xy-center)@direction
        v = np.asarray(meta['velocity_axis_kms'])
        valid = np.asarray(meta['validity_mask'], bool)
        # Re-assert native spatial footprint; older validity masks mark velocity only.
        spatial_valid = (pix[:,0]>=0)&(pix[:,0]<header['NAXIS1'])&(pix[:,1]>=0)&(pix[:,1]<header['NAXIS2'])
        valid &= spatial_valid[None,:]
        prob = np.load(cache/row['probability_file'])
        raw_positive += int((prob>=.075).sum())
        invalid_positive += int(((prob>=.075)&~valid).sum())
        dv = float(np.median(np.abs(np.diff(v))))
        ds = float(np.median(np.abs(np.diff(s))))
        cut = {'cut_id': f'c-{i:05d}', 'center_xy_kpc': center.tolist(), 'direction_xy': direction.tolist(),
               'slit_width_kpc': float(meta['slit_width_pix']*meta['spatial_window_kpc']/meta['pixel_window_size']),
               'position_window_kpc': [float(s.min()-ds/2),float(s.max()+ds/2)],
               'velocity_window_kms': [float(v.min()-dv/2),float(v.max()+dv/2)]}
        found, _ = extract_evidence(prob, valid, v, xy, s, cut['cut_id'], first_id=len(detections))
        cuts.append(cut); detections.extend(found)
        legacy.extend(to_legacy_detection(d,cut) for d in found)
        observations.append((xy,v,valid,prob))
    payload = {'schema_version': '2.0.0', 'study_id': 'real-pv-test-v2', 'galaxy_id': galaxy_id,
               'coordinate_frame': 'local_tangent_plane_kpc_heliocentric_velocity_kms',
               'resolution': {'beam_fwhm_kpc': beam_kpc, 'spatial_bin_kpc': ds, 'velocity_bin_kms': dv,
                              'native_velocity_channel_spacing_kms':
                                  abs(initial['native_velocity_max_kms']-initial['native_velocity_min_kms'])/(header['NAXIS3']-1)},
               'evidence_policy': {'region_semantics': 'thresholded_cnn_filled_region', 'probability_threshold': .075,
                                   'blind_cuts_only': True, 'scope': 'all_selected_cuts'}, 'cuts': cuts, 'detections': detections}
    validate_pv_input(payload)
    extraction_seconds = perf_counter()-started
    started = perf_counter()
    output = reconstruct_shells({'study_id': payload['study_id'], 'galaxy': {'galaxy_id':galaxy_id}, 'detections':legacy})
    reconstruction_seconds = perf_counter()-started
    # Catalog is deliberately loaded only AFTER all predictions are fixed.
    table = load_bagetakos_table7(catalog_path, target_galaxy=initial['galaxy'])
    truth = _catalog_records(table, origin, distance_kpc)
    coverage_sets, cnn_contacts = _covered_cuts(truth, observations)
    coverage = [len(c) for c in coverage_sets]
    geometry_only_matches, _ = catalog_match(output['shells'], truth, max(beam_kpc), dv)
    detection_cuts = {d['detection_id']:d['cut_id'] for d in detections}
    candidate_cuts = [{detection_cuts[d] for d in c['member_detection_ids']} for c in output['shells']]
    matches, eligibility = catalog_match(output['shells'], truth, max(beam_kpc), dv,
                                         candidate_cuts=candidate_cuts, coverage_by_catalog=coverage_sets)
    matched_rows = []
    for i,j in matches:
        candidate, ref = output['shells'][i], truth[j]
        matched_rows.append({'candidate_id': candidate['candidate_id'], 'catalog_id': ref['catalog_id'],
                             'catalog_type': ref['type'], 'covering_cuts': coverage[j],
                             'center_error_kpc': float(np.hypot(candidate['center']['x_kpc']-ref['x_kpc'],candidate['center']['y_kpc']-ref['y_kpc'])),
                             'major_radius_relative_error': candidate['geometry']['semi_major_kpc']/ref['radius_kpc']-1,
                             'velocity_center_error_kms': candidate['center']['velocity_kms']-ref['velocity_kms'],
                             'observed_half_width_kms': candidate['kinematics']['velocity_half_width_kms'],
                             'catalog_vexp_kms': ref['vexp_kms']})
    covered_indices = [j for j,n in enumerate(coverage) if n>=2]
    covered_matched = sum(j in covered_indices for _,j in matches)
    metrics = {'galaxy': initial['galaxy'], 'galaxy_id': galaxy_id, 'cuts':len(cuts), 'detections':len(detections),
               'candidates':len(output['shells']), 'catalog_shells':len(truth),
               'geometry_only_match_count':len(geometry_only_matches),
               'covered_by_two_cuts':len(covered_indices), 'matched_covered_shells':covered_matched,
               'covered_catalog_recall': covered_matched/len(covered_indices) if covered_indices else None,
               **_metric_counts(len(output['shells']),len(truth),len(matches)),
               'catalog_shells_with_multiple_eligible_candidates': int((eligibility.sum(axis=0)>1).sum()),
               'candidates_eligible_for_multiple_catalog_shells': int((eligibility.sum(axis=1)>1).sum()),
               'probability_pixels_above_threshold': raw_positive, 'invalid_pixels_above_threshold_removed':invalid_positive,
               'extraction_seconds':extraction_seconds, 'reconstruction_seconds':reconstruction_seconds}
    directory.mkdir(parents=True, exist_ok=False)
    for name, data in [('evidence.json',payload),('deterministic_output.json',output),('catalog_truth.json',truth),
                       ('catalog_coverage.json',dict(zip((str(t['catalog_id']) for t in truth),coverage))),
                       ('catalog_covered_cut_ids.json',dict(zip((str(t['catalog_id']) for t in truth),coverage_sets))),
                       ('catalog_cnn_contact.json',{'criterion':'at least one valid probability pixel >=0.075 inside catalog envelope; optimistic contact, not a shell detection',
                                                   'cut_ids_by_catalog_shell':dict(zip((str(t['catalog_id']) for t in truth),cnn_contacts))}),
                       ('matches.json',matched_rows),('metrics.json',metrics),
                       ('expansion_diagnostics.json',_expansion_checks(output['shells'],detections))]:
        (directory/name).write_text(json.dumps(data,indent=2,allow_nan=False))
    return metrics, payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--catalog',type=Path,default=Path('J_AJ_141_23_table7.dat.txt'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    manifest=json.loads((args.cache/'manifest.json').read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    results=[]
    for i, galaxy in enumerate(sorted({r['galaxy'] for r in manifest['rows']})):
        rows=[r for r in manifest['rows'] if r['galaxy']==galaxy]
        metrics,payload=evaluate_galaxy(rows,args.cache,args.catalog,f'g-{i:03d}',args.output/galaxy)
        results.append(metrics)
        print(json.dumps(metrics),flush=True)
        # Export complete v2 request. A separate local packet is generated after
        # inspecting only numerical detections, never catalog matches.
        (args.output/galaxy/'llm_request.json').write_text(json.dumps(build_pv_request(payload),indent=2,allow_nan=False))
    all_pred=sum(r['candidates'] for r in results)
    all_truth=sum(r['catalog_shells'] for r in results)
    all_matched=sum(r['tp'] for r in results)
    summary={'scope':'exploratory frozen reconstruction on real blind CNN cuts',
             'reconstruction_configuration':asdict(ReconstructionConfig()),
             'extraction':{'threshold':.075,'minimum_area_pixels':4,'connectivity':4,'validity_masked':True},
             'matching_rule':'center<=max(catalog_major_radius,beam_major); radius_ratio 0.5..2; dv<=max(catalog_vexp,2 channels); at least two candidate cuts intersect catalog envelope; one-to-one',
             'cnn_provenance':{k:v for k,v in manifest.items() if k!='rows'},
             'aggregate':_metric_counts(all_pred,all_truth,all_matched),'galaxies':results,
             'limitations':['catalog precision treats unmatched candidates as false for bookkeeping, not confirmed false discoveries',
                            'coverage is catalog-envelope intersection with two cuts, not a sensitivity guarantee',
                            'geometric multiple-match counts are ambiguity proxies, not verified merge/fragment labels',
                            'centroid baseline estimates velocity half-width, not an expansion speed',
                            'published test data have been inspected previously; this is not a newly sealed test']}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary['aggregate'],indent=2))


if __name__=='__main__':
    main()
