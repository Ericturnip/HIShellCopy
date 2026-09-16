"""CLI regression checks for collaborator recipes, using tiny synthetic files."""
import json
import os
from pathlib import Path
import subprocess
import sys

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
import pytest


def _run(tmp_path, *args):
    env = {**os.environ, 'MPLCONFIGDIR': str(tmp_path/'mpl')}
    return subprocess.run([sys.executable, *args], capture_output=True, text=True,
                          env=env, timeout=60)


@pytest.mark.parametrize('combined', [False, True])
def test_audit_skips_uncovered_shell_and_uses_only_hoii_rows(tmp_path, combined):
    run = tmp_path/'run'
    result = run/'results_cached/ho_ii'
    result.mkdir(parents=True)
    (run/'predictions').mkdir()
    wcs = WCS(naxis=3)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN', 'VRAD']
    wcs.wcs.cunit = ['deg', 'deg', 'm/s']
    wcs.wcs.crval = [124.7, 70.7, 150000.]
    wcs.wcs.cdelt = [-.001, .001, 2000.]
    cube = tmp_path/'cube.fits'
    fits.PrimaryHDU(np.zeros((2,4,4), dtype='float32'), header=wcs.to_header()).writeto(cube)
    meta = tmp_path/'hoii.json'
    meta.write_text(json.dumps({'source_cube_path': str(cube), 'adopted_distance_mpc':3.4}))
    rows = [{'galaxy':'ho_ii','metadata_path':str(meta)}]
    if combined:
        rows.insert(0, {'galaxy':'ddo53', 'metadata_path':str(tmp_path/'must-not-read.json')})
    (run/'predictions/manifest.json').write_text(json.dumps({'rows':rows}))
    documents = {
        'evidence.json': {'cuts':[], 'detections':[]},
        'deterministic_output.json': {'shells':[]},
        'catalog_truth.json': [{'catalog_id':1, 'type':1}],
        'matches.json': [], 'catalog_covered_cut_ids.json': {'1':[]},
        'catalog_cnn_contact.json': {'cut_ids_by_catalog_shell': {'1':[]}},
    }
    for name, value in documents.items():
        (result/name).write_text(json.dumps(value))
    output = tmp_path/'audit'
    command = _run(tmp_path, '-m', 'hishells_pv.experimental.reconstruction.recipes.audit_hoii',
                   '--run-root', str(run), '--output', str(output))
    assert command.returncode == 0, command.stderr
    audit = json.loads((output/'audit.json').read_text())
    assert audit['summary']['unobserved_catalog_ids'] == [1]
    assert audit['panel_selection'] == []


def test_importing_audit_does_not_parse_arguments_or_write_outputs(tmp_path):
    command = _run(tmp_path, '-c',
                   'import hishells_pv.experimental.reconstruction.recipes.audit_hoii')
    assert command.returncode == 0, command.stderr


@pytest.mark.parametrize('batch_size', ['0', '-1'])
def test_cache_rejects_nonpositive_batch_before_reading_data(tmp_path, batch_size):
    command = _run(tmp_path, '-m', 'hishells_pv.experimental.reconstruction.cache_real_predictions',
                   '--data-root', str(tmp_path/'missing-data'),
                   '--model', str(tmp_path/'missing-model.keras'),
                   '--output', str(tmp_path/'predictions'), '--batch-size', batch_size)
    assert command.returncode == 2
    assert 'batch-size must be positive' in command.stderr
    assert not (tmp_path/'predictions').exists()
