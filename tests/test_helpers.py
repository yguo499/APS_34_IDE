"""Helpers of experiment_setup.py and postprocess.py, and the shipped config_instr template."""

import os
import numpy as np
import pytest

from conftest import DET_R, DET_P, QUARTER_AREA, make_scan, write_frame, energy_scan

es = pytest.importorskip('cohere_beamlines.aps_34ide.experiment_setup')
pp = pytest.importorskip('cohere_beamlines.aps_34ide.postprocess')


# ------------------------------------------------------------------------------------------------- experiment_setup

def test_set_param():
    text = 'a = 1\n//detdist = 200.0\n    // comment\n'
    assert es.set_param(text, 'a', '2') == 'a = 2\n//detdist = 200.0\n    // comment\n'
    # a commented-out key is replaced in place, not appended
    assert es.set_param(text, 'detdist', '194.0') == 'a = 1\ndetdist = 194.0\n    // comment\n'
    assert es.set_param(text, 'new', '"x"') == text + 'new = "x"\n'
    # backslashes in the value are written as they are (not read as regex group references)
    assert 'path = "C:\\1\\data"' in es.set_param('path = "old"\n', 'path', '"C:\\1\\data"')
    # a key is matched as a whole name: 'det_P' does not replace 'det_P_old'
    assert es.set_param('det_P_old = 1\n', 'det_P', '[0.0, 0.0, 1.0]').endswith('det_P = [0.0, 0.0, 1.0]\n')


def test_suggested_threshold():
    assert es.suggested_threshold(0.0) == es.MIN_THRESHOLD
    assert es.suggested_threshold(11.0) == pytest.approx(round(11 + 5 * np.sqrt(11), 1))


def test_estimate_background(tmp_path):
    folder = tmp_path / 'AuSTO1_1'
    folder.mkdir()
    rng = np.random.default_rng(0)
    for i in range(1, 9):
        frame = np.full((531, 514), 7, dtype=np.int32)
        frame[:19, :] = -1                                   # gap: excluded from the median
        frame[200:210, 300:310] = 5000                       # Bragg peak: too small to move the median
        write_frame(str(folder / f'crys_{i:03d}.h5'), 1, 8.0 + 0.01 * i, QUARTER_AREA, frame=frame, rng=rng)
    (folder / '._crys_001.h5').write_bytes(b'AppleDouble')
    assert es.estimate_background(str(folder), every=2) == 7.0
    assert es.estimate_background(str(tmp_path)) is None


def test_scan_folder(tmp_path):
    make_scan(tmp_path, 279781, energy_scan(7.9, 2), QUARTER_AREA, extras=False)
    assert os.path.basename(es.scan_folder(str(tmp_path), 279781)) == 'AuSTO1_279781'
    assert es.scan_folder(str(tmp_path), 279782) is None


def test_init_settings_config_instr(tmp_path, data_dir):
    ut = pytest.importorskip('cohere_core.utilities')
    settings, created = es.init_settings(str(tmp_path / 'settings'), data_dir,
                                         overrides={'det_P': str([-21.0, -28.0, 195.5])})
    conf = ut.read_config(os.path.join(settings, 'config_instr'))
    assert conf['data_dir'] == data_dir.replace(os.sep, '/')
    assert conf['detector'] == '34ideEiger2'
    assert conf['det_R'] == DET_R
    assert conf['det_P'] == [-21.0, -28.0, 195.5]
    assert 'darkfield_filename' not in conf
    with open(os.path.join(settings, 'config_instr')) as f:
        assert f.read().count('det_P =') == 1
    # the written config passes cohere's type check against this module's schema
    ver = pytest.importorskip('cohere_core.utilities.config_verifier')
    import cohere_beamlines.aps_34ide.instr_schema as schema
    assert ver.verify_types(schema.get_config_schema(), conf) == ''
    # an existing, non-empty settings folder is not overwritten
    with pytest.raises(ValueError, match='not empty'):
        es.init_settings(settings, data_dir)


def test_template_calibration_matches_tests():
    template = os.path.join(os.path.dirname(es.__file__), 'configuration', 'config_instr')
    with open(template) as f:
        text = f.read()
    assert f'det_R = {DET_R}' in text and f'det_P = {DET_P}' in text


# ------------------------------------------------------------------------------------------------------ postprocess

@pytest.mark.parametrize('d, lattice, expected', [
    (4.0782 / np.sqrt(3), 'fcc', (1, 1, 1)),
    (4.0782 / 2, 'fcc', (2, 0, 0)),
    (2.3312, 'fcc', (1, 1, 1)),                 # the crys_001 peak
    (4.0782 / np.sqrt(2), 'fcc', (1, 1, 1)),    # {110} is forbidden for fcc: nearest allowed is {111}
    (4.0782 / np.sqrt(2), 'bcc', (1, 1, 0)),
    (4.0782 / 2, 'diamond', (1, 1, 1)),         # {200} is forbidden for diamond
    (4.0782, 'sc', (1, 0, 0)),
])
def test_index_cubic(d, lattice, expected):
    hkl, n, d_hkl = pp.index_cubic(d, 4.0782, lattice)
    assert hkl == expected
    assert n == sum(i * i for i in expected)
    assert d_hkl == pytest.approx(4.0782 / np.sqrt(n))


def test_grain_size_of_a_sphere():
    r = 10                                                   # voxels
    z, y, x = np.mgrid[-15:16, -15:16, -15:16]
    sphere = ((x ** 2 + y ** 2 + z ** 2) <= r ** 2).astype(float)
    steps = np.diag([2.0, 2.0, 2.0])                         # nm per voxel
    volume, diameter, extents = pp.grain_size(sphere * (1 + 0j), sphere, steps, 0.1)
    assert volume == pytest.approx(4 / 3 * np.pi * (2 * r) ** 3, rel=0.03)
    assert diameter == pytest.approx(2 * 2 * r, rel=0.02)
    assert len(extents) == 3 and extents == sorted(extents)
    assert extents[0] == pytest.approx(2 * 2 * r, rel=0.06)
