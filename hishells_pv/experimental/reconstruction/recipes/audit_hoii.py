"""Evaluation-only Holmberg II failure audit; never feeds reconstruction."""
import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from hishells_pv.experimental.reconstruction.real_data_test import tangent_xy

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True, help='Holmberg II run containing predictions/ and results_cached/ho_ii/')
    parser.add_argument('--output', type=Path, required=True, help='New directory for audit JSON and PNGs')
    args = parser.parse_args()
    root = args.run_root.resolve()
    result = root/'results_cached/ho_ii'
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    read = lambda name: json.loads((result/name).read_text())
    evidence = read('evidence.json')
    shells = read('deterministic_output.json')['shells']
    truth = read('catalog_truth.json')
    matches = read('matches.json')
    covered = read('catalog_covered_cut_ids.json')
    contacts = read('catalog_cnn_contact.json')['cut_ids_by_catalog_shell']
    cuts = {x['cut_id']: x for x in evidence['cuts']}
    detections = {x['detection_id']: x for x in evidence['detections']}
    rows = [row for row in json.loads((root/'predictions/manifest.json').read_text())['rows']
            if row['galaxy'] == 'ho_ii']
    if not rows:
        raise ValueError('prediction manifest contains no ho_ii rows')
    initial = json.loads(Path(rows[0]['metadata_path']).read_text())
    header = fits.getheader(initial['source_cube_path'])
    wcs = WCS(header).celestial
    origin = SkyCoord(*wcs.wcs.crval, unit='deg', frame='icrs')
    distance = initial['adopted_distance_mpc']*1000


    @lru_cache(maxsize=64)
    def load_cut(cut_id):
        row = rows[int(cut_id.split('-')[1])]
        meta = json.loads(Path(row['metadata_path']).read_text())
        pix = np.asarray(meta['posxy_pix'])
        xy = tangent_xy(wcs.pixel_to_world(pix[:,0], pix[:,1]), origin, distance)
        c = cuts[cut_id]
        s = (xy-np.asarray(c['center_xy_kpc']))@np.asarray(c['direction_xy'])
        v = np.asarray(meta['velocity_axis_kms'])
        valid = np.asarray(meta['validity_mask'], bool)
        valid &= ((pix[:,0]>=0)&(pix[:,0]<header['NAXIS1'])&(pix[:,1]>=0)&(pix[:,1]<header['NAXIS2']))[None,:]
        return np.load(row['image_path']), np.load(root/'predictions'/row['probability_file']), xy, s, v, valid


    def envelope(t, xy, v):
        dx, dy = xy[:,0]-t['x_kpc'], xy[:,1]-t['y_kpc']
        angle = np.radians(t['pa_deg'])
        rho = ((dx*np.sin(angle)+dy*np.cos(angle))/t['radius_kpc'])**2
        rho += ((dx*np.cos(angle)-dy*np.sin(angle))/(t['radius_kpc']*t['axis_ratio']))**2
        half = np.full_like(rho,10.) if t['type']==1 else (t['vexp_kms'] or 0.)*np.sqrt(np.maximum(0.,1-rho))
        return (rho[None,:]<=1)&(np.abs(v[:,None]-t['velocity_kms'])<=half[None,:])


    matched_ids = {m['candidate_id'] for m in matches}
    matched_truth = {m['catalog_id'] for m in matches}
    candidate_rows = []
    for candidate in shells:
        members = [detections[d] for d in candidate['member_detection_ids']]
        centers = {tuple(np.round(cuts[d['cut_id']]['center_xy_kpc'],6)) for d in members}
        radii = [float(np.hypot(candidate['center']['x_kpc']-t['x_kpc'],candidate['center']['y_kpc']-t['y_kpc'])/t['radius_kpc']) for t in truth]
        candidate_rows.append({
            'candidate_id': candidate['candidate_id'], 'matched': candidate['candidate_id'] in matched_ids,
            'distinct_cut_count': len({d['cut_id'] for d in members}),
            'distinct_sampling_center_count': len(centers),
            'minimum_catalog_radius_normalized_separation': min(radii),
            'member_detection_ids': candidate['member_detection_ids'],
            'censored_member_count': sum('validity_censored' in d['quality_flags'] for d in members),
        })
    unmatched = [r for r in candidate_rows if not r['matched']]
    summary = {
        'scope': 'evaluation-only; catalog-guided diagnostic panels, not inference input',
        'candidate_count':len(candidate_rows), 'unmatched_count':len(unmatched),
        'unobserved_catalog_ids': [],
        'unmatched_within_one_catalog_major_radius':sum(r['minimum_catalog_radius_normalized_separation']<=1 for r in unmatched),
        'unmatched_one_to_three_catalog_major_radii':sum(1<r['minimum_catalog_radius_normalized_separation']<=3 for r in unmatched),
        'unmatched_beyond_three_catalog_major_radii':sum(r['minimum_catalog_radius_normalized_separation']>3 for r in unmatched),
        'all_candidates_distinct_sampling_center_counts':dict(Counter(r['distinct_sampling_center_count'] for r in candidate_rows)),
        'unmatched_distinct_sampling_center_counts':dict(Counter(r['distinct_sampling_center_count'] for r in unmatched)),
        'warning': 'Distance ignores velocity; nearby is not proof of a duplicate, distant is not proof of a false detection. Distinct centers are not independent resolution elements.',
    }
    panels = []
    for t in truth:
        if t['catalog_id'] in matched_truth:
            continue
        if not covered[str(t['catalog_id'])]:
            summary['unobserved_catalog_ids'].append(t['catalog_id'])
            continue
        # Strongest CNN contact is deliberately optimistic and catalog-guided.
        def strength(cut_id):
            raw, prob, xy, s, v, valid = load_cut(cut_id)
            mask = envelope(t,xy,v)&valid
            return float(prob[mask].sum())
        best = max(covered[str(t['catalog_id'])], key=strength)
        panels.append({'kind':'missed', 'id':t['catalog_id'], 'cut_id':best,
                       'truth':t, 'velocity':t['velocity_kms'],
                       'xy':[t['x_kpc'],t['y_kpc']],
                       'title':f'Missed catalog {t["catalog_id"]}, type {t["type"]}; strongest contact cut {best}'})
    rng = np.random.default_rng(20260914)
    for name, predicate in [('near',lambda d:d<=1), ('intermediate',lambda d:1<d<=3), ('far',lambda d:d>3)]:
        group = [r for r in unmatched if predicate(r['minimum_catalog_radius_normalized_separation'])]
        for index in sorted(rng.choice(len(group),min(4,len(group)),replace=False)):
            r = group[int(index)]
            member = max((detections[d] for d in r['member_detection_ids']),key=lambda d:d['probability']['mean'])
            panels.append({'kind':name,'id':r['candidate_id'],'cut_id':member['cut_id'],
                           'truth':None,'velocity':member['centroid']['velocity_kms'],
                           'xy':member['centroid']['xy_kpc'],
                           'title':f'Unmatched {r["candidate_id"]} ({name}); {r["distinct_cut_count"]} cuts / {r["distinct_sampling_center_count"]} centers'})

    for start in range(0,len(panels),4):
        group = panels[start:start+4]
        fig, axes = plt.subplots(len(group),2,figsize=(12,3.1*len(group)),squeeze=False)
        for line, panel in enumerate(group):
            raw, prob, xy, s, v, valid = load_cut(panel['cut_id'])
            center = cuts[panel['cut_id']]
            along = float((np.asarray(panel['xy'])-center['center_xy_kpc'])@np.asarray(center['direction_xy']))
            spatial_width = max(.65,1.4*panel['truth']['radius_kpc']) if panel['truth'] else .85
            vv, ss = np.meshgrid(v,s,indexing='ij')
            region = valid & (np.abs(ss-along)<spatial_width)&(np.abs(vv-panel['velocity'])<35)
            vals = raw[region]
            lo, hi = np.percentile(vals,[2,98]) if vals.size else (0,1)
            for column, array in enumerate([raw,prob]):
                ax = axes[line,column]
                artist = ax.pcolormesh(s,v,np.ma.masked_where(~valid,array),shading='nearest',
                                      cmap='gray' if column==0 else 'magma',
                                      vmin=lo if column==0 else 0,vmax=hi if column==0 else 1,rasterized=True)
                if np.any((prob>=.075)&valid):
                    ax.contour(s,v,(prob>=.075)&valid,levels=[.5],colors=['cyan'],linewidths=.6)
                if panel['truth']:
                    mask = envelope(panel['truth'],xy,v)&valid
                    if mask.any(): ax.contour(s,v,mask,levels=[.5],colors=['lime'],linewidths=1.2)
                ax.set_xlim(max(s.min(),along-spatial_width),min(s.max(),along+spatial_width))
                ax.set_ylim(max(v.min(),panel['velocity']-35),min(v.max(),panel['velocity']+35))
                ax.set_xlabel('Position along cut (kpc)'); ax.set_ylabel('Velocity (km/s)')
                ax.set_title(panel['title'] if column==0 else 'CNN probability (fixed 0–1 scale)',fontsize=9)
                if column==1: fig.colorbar(artist,ax=ax,fraction=.03)
        fig.suptitle('Holmberg II diagnostic ONLY | cyan: CNN >= 0.075 | green: catalog evaluation envelope',fontsize=10)
        fig.tight_layout(rect=(0,0,1,.97))
        fig.savefig(out/f'panel_{start//4+1:02d}.png',dpi=145)
        plt.close(fig)
    (out/'audit.json').write_text(json.dumps({'summary':summary,'candidates':candidate_rows,'panel_selection':panels},indent=2))
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
