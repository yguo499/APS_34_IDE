"""
Creates a cohere experiment for APS 34-ID-E (aps_34ide) data.

Command line (entry point to add to pyproject [project.scripts]):
    aps_34ide_setup = "cohere_beamlines.aps_34ide.experiment_setup:main"

    aps_34ide_setup <working_dir> <data_dir> [--scan N] [--experiment_id ID]
                    [--detector NAME] [--darkfield FILE]
                    [--det_R RX RY RZ] [--det_P PX PY PZ]
                    --processing {cp,torch,np,auto} [--device IDS] --reconstructions N --algorithm SEQ
                    [--complex_mode {AmpPhase,ReIm}] [--displacement {Q,none}] [--strain {yes,no}]

The reconstruction (config_rec) choices are required on purpose, so that every experiment states them explicitly.
The display (config_disp) options are optional; without them the template's (cohere's default) values are kept.

Differences from aps_34idc/experiment_setup.py:
  * the metadata driver is data_dir (scan folders <sample>_<scan> with one .h5 per frame),
    not a SPEC file, so there is no SPEC #D date and no AD<det>_<specbase> data dir guess;
  * there is no darkfield/whitefield lookup by date; a darkfield/mask file is used only
    when given, otherwise the line stays commented out in config_instr;
  * experiment_id, scan and beamline are written into conf/config (the 34idc version
    copies the template, which keeps beamline = "aps_34idc" and experiment_id
    "cohere-defaults", and always creates <working_dir>/cohere-defaults_1);
  * the detector geometry (LaueGo calibration det_R, det_P), which is not in the .h5 files,
    is taken from the template or can be given on the command line.
"""

import os
import re
import argparse
from shutil import copy
from pathlib import Path

BEAMLINE = 'aps_34ide'
# must equal the .name of the EIGER2 CdTe 1M class in aps_34ide/detectors.py
DEFAULT_DETECTOR = '34ideEiger2'
SCAN_DIR_RE = re.compile(r'^(?P<sample>.*)_(?P<scan>\d+)$')


def find_scans(data_dir, sample=None):
    """Returns sorted list of (sample, scan) for folders in data_dir named <sample>_<scan>."""
    found = []
    for name in sorted(os.listdir(data_dir)):
        m = SCAN_DIR_RE.match(name)
        if m is None or not os.path.isdir(os.path.join(data_dir, name)):
            continue
        if sample is not None and m.group('sample') != sample:
            continue
        found.append((m.group('sample'), int(m.group('scan'))))
    return sorted(found, key=lambda e: e[1])


def template_dir():
    """cohere-defaults directory of a cohere-ui source checkout, or None."""
    try:
        import cohere_ui
    except ImportError:
        return None
    d = os.path.join(Path(cohere_ui.__file__).parents[2], 'cohere-defaults')
    return d if os.path.isdir(d) else None


def converter_version():
    """cohere-ui's current config-format version (5 at the time of writing), or 5 if cohere-ui is not installed."""
    try:
        import cohere_ui.api.convertconfig as conv
        return conv.get_version()
    except Exception:
        return 5


def set_param(filedata, key, value):
    """
    Replaces the first 'key = ...' line in a config file text, also when it is commented out ('//key = ...'),
    so the value stays at its documented position; appends the line if the key is not present.
    """
    line = f'{key} = {value}'
    pattern = re.compile(rf'^[ \t]*(//[ \t]*)?{re.escape(key)}[ \t]*=.*$', re.MULTILINE)
    if pattern.search(filedata):
        return pattern.sub(lambda m: line, filedata, count=1)
    return filedata.rstrip('\n') + '\n' + line + '\n'


PROCESSING_CHOICES = ('cp', 'torch', 'np', 'auto')
COMPLEX_MODES = ('AmpPhase', 'ReIm')
ALGORITHMS = ('ER', 'HIO', 'RAAR', 'SF')


def check_choices(processing, device, reconstructions, algorithm, complex_mode=None, displacement=None, strain=None):
    """
    Checks the reconstruction (config_rec) choices the user must make, and the optional display (config_disp)
    choices (None = keep the template value). Returns a list of problems; empty if all choices are valid.
    """
    problems = []
    if processing not in PROCESSING_CHOICES:
        problems.append(f'processing must be one of {PROCESSING_CHOICES}, got {processing!r}')
    elif processing != 'np' and device is None:
        problems.append(f'device (GPU ids, e.g. "0" or "0,1", or "all") is needed for processing {processing!r}')
    if device is not None and device != 'all' and (not isinstance(device, list) or len(device) == 0
                                                   or not all(isinstance(d, int) and d >= 0 for d in device)):
        problems.append(f'device must be "all" or a list of GPU ids, got {device!r}')
    if not isinstance(reconstructions, int) or isinstance(reconstructions, bool) or reconstructions < 1:
        problems.append(f'reconstructions must be a positive integer, got {reconstructions!r}')
    if not isinstance(algorithm, str) or not any(a in algorithm for a in ALGORITHMS) or '"' in algorithm:
        problems.append(f'algorithm must be a cohere algorithm sequence such as "3*(20*ER+180*HIO)+20*ER", '
                        f'got {algorithm!r}')
    if complex_mode is not None and complex_mode not in COMPLEX_MODES:
        problems.append(f'complex_mode must be one of {COMPLEX_MODES}, got {complex_mode!r}')
    if displacement not in ('Q', None):
        problems.append(f'displacement must be "Q" or None, got {displacement!r}')
    if strain not in (True, False, None):
        problems.append(f'strain must be True, False or None, got {strain!r}')
    elif strain and displacement is None:
        problems.append('strain needs displacement "Q"')
    return problems


def setup(working_dir, data_dir, *, processing, device, reconstructions, algorithm, complex_mode=None,
          displacement=None, strain=None, scan=None, experiment_id=None, detector=DEFAULT_DETECTOR,
          darkfield=None, overrides=None):
    """
    Creates the experiment directory with conf/config, config_instr, config_rec and config_disp
    (and config_prep, config_data when cohere-ui's default templates are found).

    The reconstruction choices have no defaults on purpose: the user must choose them.
    processing: 'cp', 'torch', 'np' or 'auto'; device: list of GPU ids or 'all' (None only for 'np');
    reconstructions: number of reconstructions; algorithm: cohere algorithm sequence.
    Optional display choices (None keeps the template value): complex_mode: 'AmpPhase' or 'ReIm';
    displacement: 'Q' (or None: not added); strain: True or False (True needs displacement 'Q').
    """
    problems = check_choices(processing, device, reconstructions, algorithm, complex_mode, displacement, strain)
    if len(problems) > 0:
        raise ValueError('invalid reconstruction/display choices:\n  ' + '\n  '.join(problems))
    working_dir = os.path.abspath(working_dir).replace(os.sep, '/')
    data_dir = os.path.abspath(data_dir).replace(os.sep, '/')
    if not os.path.isdir(data_dir):
        raise ValueError(f'data_dir {data_dir} does not exist')
    if darkfield is not None and not os.path.isfile(darkfield):
        raise ValueError(f'darkfield file {darkfield} does not exist')
    if scan is not None:
        # cohere-ui names experiment directories without spaces in the scan
        scan = str(scan).replace(' ', '')

    scans = find_scans(data_dir)
    if scan is None:
        if len(scans) == 0:
            raise ValueError(f'no <sample>_<scan> folders found in {data_dir}')
        sample, scan_no = scans[0]
        scan = str(scan_no)
        print(f'scan not given, using first scan found: {scan}')
    else:
        first = int(str(scan).replace(' ', '').split(',')[0].split('-')[0])
        sample = next((s for s, n in scans if n == first), None)
        if sample is None:
            print(f'Warning: no folder for scan {first} in {data_dir}')
    if experiment_id is None:
        experiment_id = sample if sample else 'exp'

    experiment_dir = os.path.join(working_dir, f'{experiment_id}_{scan}')
    confdir = os.path.join(experiment_dir, 'conf')
    os.makedirs(confdir, exist_ok=True)

    # main config
    templ_confdir = template_dir()
    if templ_confdir is not None:
        with open(os.path.join(templ_confdir, 'config'), 'r') as f:
            config = f.read()
        config = config.replace('ANLDIR', working_dir)
    else:
        config = ''
    config = set_param(config, 'working_dir', f'"{working_dir}"')
    config = set_param(config, 'experiment_id', f'"{experiment_id}"')
    config = set_param(config, 'scan', f'"{scan}"')
    config = set_param(config, 'beamline', f'"{BEAMLINE}"')
    # cohere-ui's config-format stamp: without it (or with an older number) cohere-ui rewrites the configs as if
    # they were in an old format, e.g. moving config_prep 'roi' to config_instr. Use cohere-ui's own number.
    config = set_param(config, 'converter_ver', str(converter_version()))
    with open(os.path.join(confdir, 'config'), 'w') as f:
        f.write(config)

    # config_instr from this beamline's template
    import cohere_beamlines
    templ_instr = os.path.join(Path(cohere_beamlines.__file__).parents[0], BEAMLINE,
                               'configuration', 'config_instr')
    with open(templ_instr, 'r') as f:
        instr = f.read()
    instr = instr.replace('__DATA_DIR__', data_dir)
    instr = instr.replace('__DETECTOR__', detector)
    if darkfield:
        instr = instr.replace('__DARKFIELD__', os.path.abspath(darkfield).replace(os.sep, '/'))
    else:
        instr = instr.replace('darkfield_filename = "__DARKFIELD__"', '//darkfield_filename = ""')
    if sample and len([s for s, _ in scans if s != sample]) > 0:
        print(f'Warning: {data_dir} also holds folders of other samples; scan ranges are matched by '
              f'scan number only and folders are visited in name order')
    for key, value in (overrides or {}).items():
        if value is not None:
            instr = set_param(instr, key, value)
    with open(os.path.join(confdir, 'config_instr'), 'w') as f:
        f.write(instr)

    # config_rec and config_disp from this beamline's templates, with the user's choices
    templ_beamline = os.path.join(Path(cohere_beamlines.__file__).parents[0], BEAMLINE, 'configuration')
    with open(os.path.join(templ_beamline, 'config_rec'), 'r') as f:
        rec = f.read()
    rec = set_param(rec, 'processing', f'"{processing}"')
    if device is not None:
        rec = set_param(rec, 'device', '"all"' if device == 'all' else str(list(device)))
    else:
        # numpy runs on the CPU: comment out the template's GPU list so it does not look like a choice
        rec = re.sub(r'^device[ \t]*=.*$', lambda m: '//' + m.group(0), rec, count=1, flags=re.MULTILINE)
    rec = set_param(rec, 'reconstructions', str(reconstructions))
    rec = set_param(rec, 'algorithm_sequence', f'"{algorithm}"')
    with open(os.path.join(confdir, 'config_rec'), 'w') as f:
        f.write(rec)

    with open(os.path.join(templ_beamline, 'config_disp'), 'r') as f:
        disp = f.read()
    disp = disp.replace('ANLDIR', experiment_dir.replace(os.sep, '/'))
    if complex_mode is not None:
        disp = set_param(disp, 'complex_mode', f'"{complex_mode}"')
    if displacement is not None:
        disp = set_param(disp, 'Bragg_displacement', f'"{displacement}"')
    if strain is not None:
        disp = set_param(disp, 'compute_strain', 'True' if strain else 'False')
    with open(os.path.join(confdir, 'config_disp'), 'w') as f:
        f.write(disp)

    # config_prep and config_data copied from cohere-ui templates when available
    if templ_confdir is not None:
        for name in ('config_prep', 'config_data'):
            copy(os.path.join(templ_confdir, name), os.path.join(confdir, name))
    else:
        print('cohere-ui cohere-defaults templates not found; config_prep and config_data not created '
              '(create them in the cohere GUI or copy them from cohere-ui/src/cohere-defaults)')

    return experiment_dir


def main():
    parser = argparse.ArgumentParser(description='create cohere experiment for APS 34-ID-E data')
    parser.add_argument("working_dir", help="directory where the experiment is created")
    parser.add_argument("data_dir", help="directory with <sample>_<scan> folders of .h5 frames")
    parser.add_argument("--scan", help="scan, scan range or list, e.g. 12 or 12-14; default: first scan found")
    parser.add_argument("--experiment_id", help="experiment id; default: sample prefix of the scan folder")
    parser.add_argument("--detector", default=DEFAULT_DETECTOR, help="detector name")
    parser.add_argument("--darkfield", help="optional darkfield/mask file")
    parser.add_argument("--det_R", type=float, nargs=3, metavar=('RX', 'RY', 'RZ'),
                        help="LaueGo detector rotation vector (radians); default: value in the template")
    parser.add_argument("--det_P", type=float, nargs=3, metavar=('PX', 'PY', 'PZ'),
                        help="LaueGo detector translation (mm); default: value in the template")

    rec = parser.add_argument_group('reconstruction choices (config_rec), required')
    rec.add_argument("--processing", required=True, choices=PROCESSING_CHOICES,
                     help="library: cp (GPU, cupy), torch (GPU, torch), np (CPU, numpy), auto (best available)")
    rec.add_argument("--device", help='GPU ids, e.g. "0" or "0,1", or "all"; required unless --processing np')
    rec.add_argument("--reconstructions", required=True, type=int, help="number of reconstructions to run, e.g. 5")
    rec.add_argument("--algorithm", required=True,
                     help='iteration sequence, e.g. "3*(20*ER+180*HIO)+20*ER" (quote it)')

    disp = parser.add_argument_group('display choices (config_disp), optional; default: the template value')
    disp.add_argument("--complex_mode", choices=COMPLEX_MODES,
                      help="arrays saved in the .vts: AmpPhase (amplitude, phase) or ReIm (real, imaginary); "
                           "default: AmpPhase")
    disp.add_argument("--displacement", choices=('Q', 'none'),
                      help="Q: add the displacement field, projected on the measured Bragg peak Q; "
                           "none: do not (default)")
    disp.add_argument("--strain", choices=('yes', 'no'),
                      help="yes: add the strain (needs --displacement Q); default: no")
    args = parser.parse_args()

    device = None
    if args.device is not None:
        if args.device.strip() == 'all':
            device = 'all'
        else:
            try:
                device = [int(d) for d in args.device.replace(' ', '').split(',')]
            except ValueError:
                parser.error(f'--device must be "all" or comma separated GPU ids, got {args.device!r}')
    choices = dict(processing=args.processing, device=device, reconstructions=args.reconstructions,
                   algorithm=args.algorithm, complex_mode=args.complex_mode,
                   displacement='Q' if args.displacement == 'Q' else None,
                   strain=None if args.strain is None else args.strain == 'yes')
    problems = check_choices(**choices)
    if len(problems) > 0:
        parser.error('; '.join(problems))

    overrides = {k: (None if getattr(args, k) is None else str([float(v) for v in getattr(args, k)]))
                 for k in ('det_R', 'det_P')}
    exp_dir = setup(args.working_dir, args.data_dir, scan=args.scan, experiment_id=args.experiment_id,
                    detector=args.detector, darkfield=args.darkfield, overrides=overrides, **choices)
    print(f'experiment created in {exp_dir}')


if __name__ == "__main__":
    main()
