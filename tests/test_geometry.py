"""
Geometry from the LaueGo detector calibration (instrument.py): the pixel-to-lab mapping, q per pixel and energy,
and get_pixelQ, get_RSM and get_geometry in the form cohere-ui uses them.
"""

import numpy as np
import pytest

from conftest import DET_R, DET_P, E_CRYS_001, make_instr

ins = pytest.importorskip('cohere_beamlines.aps_34ide.instrument')

HC = 12.398419843320026        # keV * Angstrom


def reference_q(px, py, energy):
    """
    LaueGo pixel2XYZ written out independently: XYZ = rho(R) . (xd + P), beam along +Z. Returns q in 1/Angstrom.
    """
    R = np.asarray(DET_R, dtype=float)
    angle = np.linalg.norm(R)
    k = R / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    rho = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    xd = np.array([(px - 0.5 * (1028 - 1)) * 77.1 / 1028, (py - 0.5 * (1062 - 1)) * 79.65 / 1062, 0.0])
    xyz = rho @ (xd + np.asarray(DET_P))
    return 2 * np.pi * energy / HC * (xyz / np.linalg.norm(xyz) - np.array([0.0, 0.0, 1.0]))


@pytest.fixture
def full(data_dir):
    i = make_instr(data_dir, '279728')
    return i, i.parse_metadata(279728)['scanmot_posns']


@pytest.fixture
def quarter(data_dir):
    i = make_instr(data_dir, '279781')
    return i, i.parse_metadata(279781)['scanmot_posns']


def test_rotation_matrix():
    rho = ins.rotation_matrix(DET_R)
    assert np.allclose(rho @ rho.T, np.eye(3))
    assert np.isclose(np.linalg.det(rho), 1.0)
    assert np.allclose(rho @ np.asarray(DET_R), DET_R)                       # the axis is unchanged
    assert np.allclose(ins.rotation_matrix([0, 0, np.pi / 2]) @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(ins.rotation_matrix([0, 0, 0]), np.eye(3))


def test_calibration_geometry():
    geo = ins.LaueGoDetectorGeometry(DET_R, DET_P, (1028, 1062), (77.1, 79.65))
    normal = geo.rho @ np.array([0, 0, 1.0])
    assert np.isclose(np.degrees(np.arccos(normal[2])), 36.55, atol=0.01)     # detector normal 36.6 deg from beam
    assert np.isclose(DET_P[2], 194.656)                                      # perpendicular distance (mm)
    corners = [np.degrees(np.arccos(geo.directions([x], [y])[0, 0, 2])) for x in (0, 1027) for y in (0, 1061)]
    assert 33.9 < min(corners) < 34.1 and 56.2 < max(corners) < 56.4         # 2theta covered: 34 - 56 deg


def test_pixelQ_matches_reference_mapping(full):
    i, energies = full
    q = i.get_pixelQ([323, 853, 0], 279728)                                  # 1/nm
    assert np.allclose(q / 10.0, reference_q(323, 853, energies[0]), rtol=1e-12, atol=1e-12)


def test_au111_regression(full):
    # brightest pixel of crys_001.h5 (scan 279728, x=323, y=853, 8.1518 keV): Au(111), a = 4.0782 A
    i, _ = full
    d = 2 * np.pi / np.linalg.norm(i.get_pixelQ([323, 853, 0], 279728)) * 10.0      # Angstrom
    assert d == pytest.approx(2.3312, abs=5e-4)
    assert abs(d / (4.0782 / np.sqrt(3)) - 1) < 0.011


def test_pixelQ_uses_saved_area_and_frame_energy(quarter):
    i, energies = quarter
    q = i.get_pixelQ([120, 53, 2], 279781)                                   # relative pixel in the quarter
    assert np.allclose(q / 10.0, reference_q(634, 584, energies[2]))


def test_rsm(quarter):
    i, energies = quarter
    rsm = i.get_RSM(279781)
    assert rsm.shape == (514, 531, 5, 3)                                     # (x, y, frames, 3), 1/nm
    assert np.allclose(rsm[120, 53, 2], i.get_pixelQ([120, 53, 2], 279781))
    assert np.allclose(rsm[7, 9, 4] / rsm[7, 9, 0], energies[4] / energies[0])   # fixed pixel: q scales with E


def test_rsm_uses_the_requested_scan(data_dir):
    # cohere loads all scans first, then asks for geometry: the last loaded scan must not decide the area
    i = make_instr(data_dir, '279728,279781', config={'separate_scans': True})
    for scan_range in i.datainfo4scans():
        for _, folder in scan_range:
            i.get_scan_array(folder)
    assert i.get_RSM(279728).shape == (1028, 1062, 3, 3)


def test_geometry(full):
    i, energies = full
    Trecip, Tdir, Q, ki, kf = i.get_geometry([323, 853, 0], 279728, {'config_data': {'binning': [1, 1, 1]}})
    assert np.allclose(Tdir.T @ Trecip, 2 * np.pi * np.eye(3))               # reciprocal bases
    assert np.allclose(Q, kf - ki)
    assert np.allclose(Q, reference_q(323, 853, energies[0]))                # Q at the maximum, 1/Angstrom
    assert np.isclose(np.linalg.norm(ki), 2 * np.pi * energies[0] / HC)
    assert np.isclose(np.linalg.norm(kf), np.linalg.norm(ki))
    # columns: q step of one pixel along x, one along y (1/nm) ...
    assert np.allclose(Trecip[:, 0], (reference_q(324, 853, energies[0]) - reference_q(323, 853, energies[0])) * 10)
    assert np.allclose(Trecip[:, 1], (reference_q(323, 854, energies[0]) - reference_q(323, 853, energies[0])) * 10)
    # ... and of one energy step: along Q, |dq| / |q| = dE / E
    c = Trecip[:, 2]
    assert abs(c @ Q) / np.linalg.norm(c) / np.linalg.norm(Q) > 0.999999
    assert np.isclose(np.linalg.norm(c) / 10.0 / np.linalg.norm(Q), 0.01 / energies[0])


def test_geometry_binning_and_xtal(full):
    i, _ = full
    Trecip = i.get_geometry([323, 853, 0], 279728, {})[0]
    binned = i.get_geometry([323, 853, 0], 279728, {'config_data': {'binning': [2, 3, 4]}})[0]
    assert np.allclose(binned, Trecip * np.array([2, 3, 4]))
    B, none = i.get_geometry([323, 853, 0], 279728, {}, xtal=True)
    assert none is None and np.allclose(B, Trecip)


def test_geometry_without_maximum(quarter):
    i, _ = quarter
    Trecip, Tdir, Q, ki, kf = i.get_geometry(None, 279781, {})
    assert np.all(np.isfinite(Tdir))


def test_geometry_uses_median_energy_step(quarter):
    # scan 279781 has a lagging frame: the step is the median spacing, not (last - first) / (n - 1)
    i, energies = quarter
    Trecip, _, Q, _, _ = i.get_geometry([120, 53, 1], 279781, {})
    step = np.median(np.diff(energies))
    assert np.isclose(np.linalg.norm(Trecip[:, 2]) / 10.0 / np.linalg.norm(Q), step / energies[1])


def test_geometry_falls_back_to_a_readable_scan(data_dir):
    # postprocessing asks for the last configured scan; 279790 has no folder
    i = make_instr(data_dir, '279781-279790', need_det=False)
    expected = i.get_geometry([120, 53, 1], 279781, {})
    fallback = i.get_geometry([120, 53, 1], 279790, {})
    for a, b in zip(expected, fallback):
        assert np.allclose(a, b)


def test_geometry_errors(data_dir, full):
    i, _ = full
    with pytest.raises(ValueError, match='has 3 frames'):
        i.get_pixelQ([1, 1, 9], 279728)
    with pytest.raises(NotImplementedError):
        i.get_q2(279728, 'all', None)
    with pytest.raises(ValueError, match='det_R and det_P'):
        make_instr(data_dir, '279728', calibration=False).get_pixelQ([1, 1, 0], 279728)
    with pytest.raises(ValueError, match='only energy scans'):
        make_instr(data_dir, '279785').get_RSM(279785)
