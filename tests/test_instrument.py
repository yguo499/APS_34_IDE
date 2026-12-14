"""Finding and checking scans and reading metadata (instrument.py)."""

import numpy as np
import pytest

from conftest import KHOZU_TILT, make_instr

ins = pytest.importorskip('cohere_beamlines.aps_34ide.instrument')


def scans_of(scans_dirs):
    return [[scan for scan, _ in scan_range] for scan_range in scans_dirs]


def test_create_instr_uses_the_only_detector(data_dir):
    i = make_instr(data_dir, '279781')
    assert type(i.det_obj).__name__ == 'Detector_34ideEiger2'
    assert i.scan_ranges == [[279781, 279781]]


def test_create_instr_scan_ranges(data_dir):
    i = make_instr(data_dir, '279781-279782, 279728', config={'separate_scans': True})
    assert i.scan_ranges == [[279781, 279782], [279728, 279728]]


def test_create_instr_checks_data_dir(tmp_path):
    with pytest.raises(ValueError, match='does not exist'):
        make_instr(str(tmp_path / 'missing'), '1')


def test_datainfo4scans(data_dir):
    assert scans_of(make_instr(data_dir, '279781-279782').datainfo4scans()) == [[279781, 279782]]
    assert scans_of(make_instr(data_dir, '279781-279783', prep={'exclude_scans': [279783]}).datainfo4scans()) \
        == [[279781, 279782]]


def test_frames_of_another_scan_are_caught_before_output(data_dir):
    with pytest.raises(ValueError, match='belongs to scan 279784'):
        make_instr(data_dir, '279783').datainfo4scans()


def test_scans_with_different_saved_areas_are_not_combined(data_dir):
    with pytest.raises(ValueError, match='different detector areas'):
        make_instr(data_dir, '279728,279781').datainfo4scans()
    # separate scans are fine
    assert scans_of(make_instr(data_dir, '279728,279781', config={'separate_scans': True}).datainfo4scans()) \
        == [[279728], [279781]]
    # multipeak adds the scans of each range: a range mixing areas fails, separate ranges are fine
    with pytest.raises(ValueError, match='different detector areas'):
        make_instr(data_dir, '279728-279781', config={'multipeak': True}).datainfo4scans()
    make_instr(data_dir, '279728,279781', config={'multipeak': True}).datainfo4scans()


def test_parse_metadata(data_dir):
    i = make_instr(data_dir, '279781')
    p = i.parse_metadata(279781)
    assert p['scanmot'] == 'monoE'
    assert p['detector'] == '34ideEiger2'
    assert len(p['scanmot_posns']) == 5 and p['energy'] == p['scanmot_posns'][0]
    assert p['scan_step'] == pytest.approx(np.median(np.diff(p['scanmot_posns'])))
    assert p['th'] == pytest.approx(KHOZU_TILT)
    # callers change the dictionary they get; the cached metadata must not change
    p['energy'] = -1.0
    p['scanmot_posns'][:] = 0
    q = i.parse_metadata(279781)
    assert q['energy'] > 0 and q['scanmot_posns'].min() > 0


def test_parse_metadata_constant_energy(data_dir):
    p = make_instr(data_dir, '279785').parse_metadata(279785)
    assert 'scanmot' not in p and 'scanmot_posns' not in p and 'energy' in p


def test_parse_metadata_missing_scan(data_dir):
    assert make_instr(data_dir, '279781').parse_metadata(279999) == {}


def test_parse_metadata_like_the_gui(data_dir):
    # the GUIs build the instrument without a detector and ask for the first scan's metadata
    from cohere_beamlines.aps_34ide.diffractometers import Diffractometer
    import cohere_beamlines.aps_34ide.instr_schema as schema
    i = ins.Instrument_aps_34ide(None, Diffractometer(), {'config': {}, 'config_instr': {'data_dir': data_dir}})
    p = i.parse_metadata(279728)
    keys = {f['key'] for section in schema.INSTR_FIELDS.values() for f in section}
    assert set(p) - {'scanmot_posns'} <= keys
    assert {'det_R', 'det_P', 'data_dir', 'detector'} <= keys
