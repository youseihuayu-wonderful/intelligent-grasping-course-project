"""Bounded inference of two reviewed pickles; no unpickling in the parent."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

APPROVED = {
    'original_published_rf': ('9f8dfa3244a2a13dec90665f9c0c5ddd0f9284d91bdba457095926c16d5caa47', None),
    'franco_x86_reproduction': ('c9f8c5baff74f1642a4ddbeabe483038d17d4c2f5680ebece853c5255637bf14', 16),
}
FEATURES = ('target', 'scale', 'mass_kg', 'sliding_friction', 'x_m', 'y_m',
            'yaw_rad', 'opening_m', 'closing_force_n', 'close_trigger_m', 'descent_speed_m_s')
TARGETS = ('bowl', 'bottle', 'spoon', 'glass', 'pen')
THREAD_ENV = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS')


def _digest(content):
    return hashlib.sha256(content).hexdigest()


def _features(features):
    if type(features) is not list or len(features) != 640:
        raise ValueError('Replay requires exactly 640 feature dictionaries')
    for row in features:
        if type(row) is not dict or set(row) != set(FEATURES):
            raise ValueError('Replay input must contain only approved features, no labels or IDs')
        if row['target'] not in TARGETS:
            raise ValueError('Unknown target')
        if any(type(row[key]) not in (int, float) or not math.isfinite(row[key]) for key in FEATURES[1:]):
            raise ValueError('Replay requires finite numeric features')


def _request(name, spec):
    if name not in APPROVED or type(spec) is not dict or set(spec) != {'path', 'sha256', 'max_depth'}:
        raise ValueError('Unsupported replay artifact request')
    digest, depth = APPROVED[name]
    if spec['sha256'] != digest or spec['max_depth'] != depth:
        raise ValueError('Artifact hash/depth is not pre-reviewed')
    path = Path(spec['path']).resolve(strict=True)
    if not path.is_file() or _digest(path.read_bytes()) != digest:
        raise ValueError('Approved artifact bytes do not match')
    return path


def _parameters(depth):
    return dict(n_estimators=300, max_depth=depth, max_features='sqrt', min_samples_leaf=1,
                n_jobs=1, random_state=5644, criterion='gini', bootstrap=True, class_weight=None)


def _profile(work, worker, features, model):
    quote = lambda p: json.dumps(str(Path(p).resolve()))
    dirs = [Path('/System/Library'), Path('/usr/lib'), Path('/private/var/db/dyld'),
            Path(sys.base_prefix).resolve(), Path(sys.prefix).resolve(), work]
    files = [worker, features, model, Path('/dev/null'), Path('/dev/urandom'), Path('/dev/random')]
    excluded = ('/Users', '/System/Volumes/Data/Users', '/Volumes', '/private/tmp', '/tmp',
                '/private/var/folders', '/var/folders', '/private/var/root', '/var/root',
                '/opt/homebrew/var', '/usr/local/var')
    sysctls = ('kern.ostype', 'kern.osrelease', 'kern.osversion', 'kern.version', 'kern.hostname',
               'kern.osproductversion', 'hw.machine', 'hw.model', 'hw.ncpu', 'hw.activecpu',
               'hw.logicalcpu', 'hw.physicalcpu', 'hw.logicalcpu_max', 'hw.physicalcpu_max',
               'hw.memsize', 'hw.optional.arm64', 'hw.cputype')
    return ('(version 1)\n(deny default)\n'
            '(allow process-exec (literal ' + quote(sys.executable) + '))\n'
            '(allow file-read-metadata)\n'
            '(allow sysctl-read ' + ' '.join('(sysctl-name ' + json.dumps(k) + ')' for k in sysctls) + ')\n'
            '(allow file-read* (require-all ' + ' '.join('(require-not (subpath ' + json.dumps(p) + '))' for p in excluded) + '))\n'
            '(allow file-read* ' + ' '.join('(subpath ' + quote(p) + ')' for p in dirs)
            + ' ' + ' '.join('(literal ' + quote(p) + ')' for p in files) + ')\n'
            '(allow file-map-executable ' + ' '.join('(subpath ' + quote(p) + ')' for p in [Path('/System'), *dirs[1:-1]]) + ')\n'
            '(allow file-write* (subpath ' + quote(work) + ') (literal "/dev/null"))\n')


def _normalized(raw, paths):
    text = raw.decode('utf-8', errors='replace')
    for path, replacement in sorted(paths, key=lambda item: len(str(item[0])), reverse=True):
        text = text.replace(str(path), replacement)
    # Runtime warnings may contain home-relative package locations beyond sys.prefix.
    import re
    text = re.sub(r'/(?:Users|private|tmp|Volumes)/[^\s\"\'\n:]+', '<private-path>', text)
    return {'text': text, 'raw_sha256': _digest(raw), 'normalized': True}


def replay_models(models: dict, features: list[dict], output: Path) -> dict:
    """Replay both pinned artifacts, once each, or fail without an unrestricted fallback."""
    _features(features)
    if type(models) is not dict or set(models) != set(APPROVED):
        raise ValueError('Replay requires exactly the two approved models')
    paths = {name: _request(name, spec) for name, spec in models.items()}
    if sys.platform != 'darwin' or not Path('/usr/bin/sandbox-exec').is_file():
        raise RuntimeError('Requested replay requires the reviewed macOS sandbox')
    output = Path(output)
    output.mkdir(exist_ok=False)
    results = {}
    with tempfile.TemporaryDirectory(prefix='rf-audit-') as temporary:
        root = Path(temporary).resolve()
        worker = root / 'worker.py'
        worker.write_bytes(Path(__file__).read_bytes())
        inputs = root / 'features.json'
        inputs.write_text(json.dumps(features, allow_nan=False), encoding='utf-8')
        canary = root / 'private-read-canary'
        canary.write_text('Owned audit canary, not private user data.', encoding='utf-8')
        forbidden = root / 'forbidden-write-canary'
        for name, model in paths.items():
            work = root / name
            work.mkdir()
            (work / 'home').mkdir()
            (work / 'tmp').mkdir()
            profile = _profile(work, worker, inputs, model)
            profile_path = work / 'sandbox.sb'
            profile_path.write_text(profile, encoding='utf-8')
            result_path = work / 'result.json'
            env = dict(PATH='/usr/bin:/bin', HOME=str(work / 'home'), TMPDIR=str(work / 'tmp'),
                       LANG='C', PYTHONUTF8='1', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', TZ='UTC')
            env.update({key: '1' for key in THREAD_ENV})
            command = ['/usr/bin/sandbox-exec', '-f', str(profile_path), sys.executable,
                       str(worker), '--worker', name, str(model), str(inputs), str(result_path), str(canary), str(forbidden)]
            replacements = [(root, '<scratch>'), (model, '<approved-model>'),
                            (Path(sys.prefix).resolve(), '<python-prefix>'),
                            (Path(sys.base_prefix).resolve(), '<python-base-prefix>')]
            try:
                run = subprocess.run(command, cwd=work, env=env, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=25)
                raw, code = run.stdout, run.returncode
            except subprocess.TimeoutExpired as exc:
                raw, code = exc.stdout or b'', 'timeout'
            diagnostics = _normalized(raw, replacements)
            (output / (name + '.diagnostics.json')).write_text(json.dumps(diagnostics, indent=2) + '\n', encoding='utf-8')
            if code != 0:
                raise RuntimeError(f'Isolated replay failed for {name} ({code}); see normalized diagnostics')
            result = json.loads(result_path.read_text(encoding='utf-8'))
            if result['model_sha256'] != APPROVED[name][0] or result['forest_parameters'] != _parameters(APPROVED[name][1]):
                raise RuntimeError('Worker result disagrees with approved model contract')
            normalized_profile = _normalized(profile.encode(), replacements)['text']
            result.update(worker_sha256=_digest(worker.read_bytes()),
                          sandbox_profile_sha256=_digest(profile.encode()),
                          normalized_sandbox_profile_sha256=_digest(normalized_profile.encode()),
                          diagnostics=diagnostics,
                          isolation={'policy': 'macOS deny-default; no network or process forks',
                                     'fresh_process': True, 'thread_environment': {key: '1' for key in THREAD_ENV},
                                     'limit': 'Canaries are tested denials, not a formal security proof; no historical producer threading claim.'})
            results[name] = result
    summary = {'status': 'passed_isolated_prediction_replay', 'models': results}
    return summary


def _worker(args):
    import socket
    name, model_path, feature_path, output_path, canary, forbidden = args
    if name not in APPROVED:
        raise ValueError('Unreviewed worker artifact')
    for operation in (lambda: Path(canary).read_bytes(), lambda: Path(forbidden).open('x')):
        try:
            operation()
        except PermissionError:
            pass
        else:
            raise RuntimeError('Sandbox canary was not permission denied')
    try:
        with socket.socket() as probe:
            probe.settimeout(1)
            probe.connect(('127.0.0.1', 9))
    except PermissionError:
        pass
    except OSError as exc:
        raise RuntimeError('Network was not permission denied') from exc
    else:
        raise RuntimeError('Network unexpectedly allowed')
    features = json.loads(Path(feature_path).read_text(encoding='utf-8'))
    _features(features)
    content = Path(model_path).read_bytes()
    digest, depth = APPROVED[name]
    if _digest(content) != digest:
        raise ValueError('Worker artifact bytes are not pre-reviewed')
    import io
    import joblib
    import numpy as np
    import scipy
    import sklearn
    from sklearn.pipeline import Pipeline
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    model = joblib.load(io.BytesIO(content))
    if type(model) is not Pipeline or len(model.steps) != 2:
        raise ValueError('Unexpected pipeline')
    vectorizer, forest = [step for _, step in model.steps]
    if type(vectorizer) is not DictVectorizer or vectorizer.sparse is not False or type(forest) is not RandomForestClassifier:
        raise ValueError('Unexpected estimator types')
    names = vectorizer.get_feature_names_out().tolist()
    expected_names = (set(FEATURES) - {'target'}) | {'target=' + target for target in TARGETS}
    if len(names) != 15 or set(names) != expected_names:
        raise ValueError('Unexpected encoded features')
    params = {key: forest.get_params(deep=False)[key] for key in _parameters(depth)}
    if params != _parameters(depth) or len(forest.estimators_) != 300 or any(type(tree) is not DecisionTreeClassifier for tree in forest.estimators_):
        raise ValueError('Unexpected forest parameters or trees')
    classes = np.asarray(model.classes_)
    if classes.shape != (2,) or set(classes.tolist()) != {0, 1}:
        raise ValueError('Unexpected binary classes')
    probabilities = np.asarray(model.predict_proba(features), dtype=np.float64)
    if probabilities.shape != (640, 2) or not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError('Invalid prediction probabilities')
    result = dict(p_success=probabilities[:, int(np.flatnonzero(classes == 1)[0])].tolist(),
                  model_sha256=digest, forest_parameters=params, encoded_features=names,
                  classes=classes.tolist(), pipeline_types=[type(step).__module__ + '.' + type(step).__qualname__ for _, step in model.steps],
                  sandbox_read_denied=True, sandbox_write_denied=True, sandbox_network_denied=True,
                  fit_called=False, runtime_versions=dict(python=sys.version.split()[0], numpy=np.__version__,
                                                         scipy=scipy.__version__, sklearn=sklearn.__version__, joblib=joblib.__version__))
    with Path(output_path).open('x', encoding='utf-8') as stream:
        json.dump(result, stream, allow_nan=False)


if __name__ == '__main__':
    if len(sys.argv) != 8 or sys.argv[1] != '--worker':
        raise SystemExit('Only the sandbox worker entry point is supported')
    _worker(sys.argv[2:])
