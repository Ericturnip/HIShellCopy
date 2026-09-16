"""Blind, fixed-budget held-out-galaxy experiment. No catalog or labels read."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from hishells_pv.pipeline.generate import _galaxy_frame_deployment_specs, _galaxy_frame_grid_angles
from hishells_pv.pv.standardized_cuts import (
    kpc_to_arcsec, moment1_velocity_map, physical_velocity_axis_kms, sample_standardized_pv,
)
from hishells_pv.utils.wcs_tools import open_cube, pixel_scales_arcsec, radec_to_xy, unit_vectors_for_pa


def generate(galaxy_id, out):
    out.mkdir(parents=True, exist_ok=False)
    (out/'pv').mkdir()
    cfg = yaml.safe_load(Path(f'training_data/configs/{galaxy_id}.yaml').read_text())
    galaxy = cfg['galaxy']
    cube_path = str(Path(cfg['cube_path']).resolve())
    start = perf_counter()
    cube, header, wcs, hdul = open_cube(cube_path)
    print(f'{galaxy_id}: cube {cube.shape}', flush=True)
    velocity, velocity_meta = physical_velocity_axis_kms(header)
    moment0 = np.nansum(np.clip(np.nan_to_num(cube), 0., None), axis=0)
    moment1 = moment1_velocity_map(cube, velocity)
    np.save(out/'moment1.npy', moment1)
    scale = float(np.mean(pixel_scales_arcsec(wcs)))
    major, minor = unit_vectors_for_pa(galaxy['pa_deg'], convention='astro')
    center = radec_to_xy(wcs, galaxy['ra_deg'], galaxy['dec_deg'])
    angles = _galaxy_frame_grid_angles(major, 22.5)
    stride = kpc_to_arcsec(.09, galaxy['distance_mpc'])/scale
    specs = _galaxy_frame_deployment_specs(
        galaxy_name=galaxy['name'], moment0=moment0, center_pix=center,
        galaxy_major=major, galaxy_minor=minor, angles_deg=angles,
        stride_pix=stride, spatial_window_kpc=5., velocity_window_kms=200.,
        mask_percentile=40., max_specs=20000,
        quality_flags=('galaxy_frame_center_grid', 'physical_grid_stride_kpc=0.09'),
    )
    assert len(angles) == 8 and len(specs) % 8 == 0
    indices = np.sort(np.random.default_rng(20260913).choice(
        len(specs)//8, min(256, len(specs)//8), replace=False))
    selected = [s for i in indices for s in specs[i*8:(i+1)*8]]
    rows = []
    for i, spec in enumerate(selected):
        pv, metadata = sample_standardized_pv(
            cube, header, moment1, spec, distance_mpc=galaxy['distance_mpc'],
            pixel_scale_arcsec=scale, slit_width_pix=3, pos_step_pix=1.,
            source_cube_path=cube_path, moment1_path=str(out/'moment1.npy'),
            fallback_velocity_kms=float(np.nanmedian(velocity)),
            velocity_axis_kms_override=velocity, velocity_meta_override=velocity_meta,
        )
        assert pv.shape == (96,256) and np.all(np.isfinite(pv))
        assert metadata['source_shell_id'] is None
        image_path = out/'pv'/f'{galaxy_id}_grid_{i:05d}.npy'
        meta_path = image_path.with_suffix('.json')
        np.save(image_path, pv)
        meta_path.write_text(json.dumps(metadata, allow_nan=False))
        rows.append(dict(galaxy=galaxy_id, filename=image_path.name,
                         cut_type='deployment_grid_standardized', split='test',
                         image_path=str(image_path), metadata_path=str(meta_path)))
        if (i+1) % 512 == 0:
            print(f'{galaxy_id}: {i+1}/{len(selected)} cuts, {perf_counter()-start:.1f}s', flush=True)
    with (out/'test_manifest.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    provenance = {
        'galaxy': galaxy_id, 'cube_path': cube_path,
        'source_grid_cuts': len(specs), 'source_grid_centers': len(specs)//8,
        'selected_centers': len(indices), 'selected_cuts': len(selected),
        'seed': 20260913, 'selected_center_indices': indices.tolist(),
        'nominal_grid_stride_kpc': .09, 'grid_max_cuts_before_random_sampling': 20000,
        'grid_mask_percentile': 40., 'angles_deg': angles,
        'generation_seconds': perf_counter()-start,
        'selection': 'Same fixed-budget recipe as Holmberg II: capped galaxy-frame grid, 256 random centers, 8 angles per center; no catalog or labels read.',
        'note': '0.09 kpc is nominal source-grid spacing, NOT final sampled-center spacing. Equal cut counts do not guarantee equal physical coverage.',
    }
    (out/'sampling_provenance.json').write_text(json.dumps(provenance, indent=2))
    hdul.close()
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New data directory; run from the repository root')
    parser.add_argument('--galaxies', nargs='+', choices=['ddo53', 'ho_ii', 'ngc_3184', 'ngc_7793'], default=['ngc_3184', 'ngc_7793'])
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    for name in dict.fromkeys(args.galaxies):
        rows.extend(generate(name, root/name))
    with (root/'test_manifest.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Finished {len(rows)} blind cuts.', flush=True)
