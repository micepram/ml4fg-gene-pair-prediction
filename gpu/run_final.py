"""Resume the fixed cell-level comparison within the shared 20-hour allowance."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from .budget import run_capped
from .common import ROOT, atomic_json, provenance, sha256
from .run_suite import CONFIGURATIONS, SEEDS, SPLITS

TOTAL_SECONDS = 20 * 3600
LAST_FIT_SECONDS = 3600
EPOCHS = 5
EXPORT_RESERVE = 240
SETTINGS = dict(hidden=64, epochs=EPOCHS, batch_size=32, amp='fp16', lr=.001,
                lr_step=1, lr_gamma=.5, weight_decay=5e-4, direction_lambda=.1,
                clip_value=1.)
SNAPSHOT = ('graphs.npz', 'graphs.json', 'profiles.npz', 'splits.json', 'top20.npy',
            'depmap.npz', 'depmap.json')
FIT_FILES = ('run.json', 'result.json', 'history.csv', 'predictions.npz', 'pair_metrics.csv')
CONTROL_SOURCES = {'run_final.py', 'final_metrics.py'}


def read(path):
    return json.loads(path.read_text())


def jobs(seed17_only=False):
    seeds = [17] if seed17_only else SEEDS
    return [(split, seed, prior, aggregation) for seed in seeds for split in SPLITS
            for prior, aggregation in CONFIGURATIONS]


def fit_name(job, profile='upstream'):
    split, seed, prior, agg = job
    return f'{profile}_{prior}_{agg}_split{split}_seed{seed}'


def budget_available(ledger, now, limit_seconds):
    if ledger['limit_seconds'] != limit_seconds:
        raise ValueError('The saved experiment has a different total allowance')
    for session in ledger['sessions']:
        if 'charged_seconds' not in session and session['deadline'] > now:
            raise RuntimeError('The previous session still holds time. Stop it cleanly or wait for its saved deadline.')
    used = sum(s.get('charged_seconds', s['reserved_seconds']) for s in ledger['sessions'])
    return max(0., limit_seconds - used)


def reserve(path, requested, now, limit_seconds=TOTAL_SECONDS):
    ledger = read(path) if path.exists() else {'limit_seconds': limit_seconds, 'sessions': []}
    granted = min(requested, budget_available(ledger, now, limit_seconds))
    if granted <= EXPORT_RESERVE:
        return None
    session = dict(start=now, deadline=now + granted, reserved_seconds=granted)
    ledger['sessions'].append(session)
    atomic_json(ledger, path)
    return session


def settle(path, session, now):
    ledger = read(path)
    active = ledger['sessions'][-1]
    if active != session:
        raise RuntimeError('Session ledger changed while training was active')
    active['charged_seconds'] = min(session['reserved_seconds'], max(0., now - session['start']))
    atomic_json(ledger, path)


def copy_verified(source, destination, expected):
    if source.is_file() and sha256(source) == expected:
        if destination.is_file() and sha256(destination) == expected:
            return
        temporary = destination.with_suffix(destination.suffix + '.part')
        shutil.copyfile(source, temporary)
        if sha256(temporary) != expected:
            raise ValueError(f'Checksum mismatch copying {source}')
        temporary.replace(destination)
    else:
        raise ValueError(f'Missing or changed input: {source}')


def training_protocol(manifest):
    """Permit launcher and reporting revisions while pinning all scientific inputs."""
    protocol = {key: value for key, value in manifest.items() if key != 'commit'}
    protocol['source_hashes'] = {name: digest for name, digest in manifest['source_hashes'].items()
                                 if name not in CONTROL_SOURCES}
    return protocol


def lock_inputs(cache, output, saved):
    hashes = {name: sha256(cache / name) for name in SNAPSHOT}
    code = provenance()
    manifest = dict(commit=code['commit'], source_hashes=code['source_hashes'],
                    upstream_commit=code['upstream_commit'], input_hashes=hashes,
                    raw_sha256=read(cache / 'cells.json')['raw_sha256'],
                    jobs=[list(job) for job in jobs()], settings=SETTINGS)
    if saved is not None and training_protocol(saved) != training_protocol(manifest):
        raise ValueError('Training code or prepared inputs changed. Resume with the pinned training protocol.')
    directory = output / 'inputs'
    directory.mkdir(exist_ok=True)
    for name, digest in hashes.items():
        copy_verified(cache / name, directory / name, digest)
    if saved is None:
        atomic_json(manifest, output / 'protocol.json')
    return saved if saved is not None else manifest


def expected_config(manifest, job, profile):
    split, seed, prior, aggregation = job
    hashes = manifest['input_hashes']
    config = dict(profile=profile, prior=prior, aggregation=aggregation, split=split, seed=seed,
                  **SETTINGS, graph_sha256=hashes['graphs.npz'], profiles_sha256=hashes['profiles.npz'],
                  splits_sha256=hashes['splits.json'], cell_source_sha256=manifest['raw_sha256'],
                  upstream_commit=manifest['upstream_commit'],
                  implementation_hashes={n: manifest['source_hashes'][n]
                                         for n in ('model.py', 'train.py', 'data.py')})
    if prior != 'native':
        config['prior_sha256'] = hashes['depmap.npz']
    return config


def completed(directory, config):
    if not (directory / 'result.json').is_file():
        return False
    result = read(directory / 'result.json')
    if result['state'] != 'complete' or result['epochs_completed'] != EPOCHS:
        raise ValueError(f'Unexpected fit state in {directory}')
    if not all((directory / file).is_file() for file in FIT_FILES):
        raise ValueError(f'Missing fit artifacts in {directory}')
    if read(directory / 'run.json')['config'] != config or result['selected_partial_epoch']:
        raise ValueError(f'Fit differs from the locked protocol in {directory}')
    return True


def import_interim(output, archive, manifest):
    reference = ROOT / 'gpu' / 'results' / 'bounded_3h' / 'artifact_manifest.json'
    hashes = {entry['path']: entry['sha256'] for entry in read(reference)['files']}
    initial_jobs = jobs()[:2]
    candidates = []
    for job in initial_jobs:
        name = fit_name(job, 'bounded')
        src = archive / name
        if not all((src / file).is_file() and sha256(src / file) == hashes[f'{name}/{file}']
                   for file in FIT_FILES):
            return
        config = expected_config(manifest, job, 'bounded')
        if config != read(src / 'run.json')['config'] or not completed(src, config):
            return
        candidates.append((name, src))
    for name, src in candidates:
        destination = output / name
        destination.mkdir(exist_ok=True)
        files = [file for file in FIT_FILES if file != 'result.json'] + ['result.json']
        for name_in_fit in files:
            copy_verified(src / name_in_fit, destination / name_in_fit, hashes[f'{name}/{name_in_fit}'])
        print(f'Reused verified interim fit {name}.', flush=True)


def find_fit(output, manifest, job):
    for profile in ('upstream', 'bounded') if job in jobs()[:2] else ('upstream',):
        folder = output / fit_name(job, profile)
        if completed(folder, expected_config(manifest, job, profile)):
            return folder
    return None


def last_fit_ledger(output, now):
    ledger = read(output / 'session_budget.json')
    if budget_available(ledger, now, TOTAL_SECONDS) > EXPORT_RESERVE:
        raise ValueError('Use the remaining time in the original shared budget first.')
    manifest = read(output / 'protocol.json')
    schedule = jobs(seed17_only=True)
    if any(find_fit(output, manifest, job) is None for job in schedule[:-1]):
        raise ValueError('The extra hour requires all nine preceding fits to be complete.')
    final_job = schedule[-1]
    if find_fit(output, manifest, final_job) is None:
        final = output / fit_name(final_job)
        if not all((final / name).is_file() for name in ('latest.pt', 'best.pt')):
            raise ValueError('The extra hour requires the existing final fit checkpoint.')
    return output / 'last_fit_budget.json'


def launch(arguments, deadline, grace=30):
    return run_capped([sys.executable, '-u', *arguments], deadline, grace=grace, cwd=ROOT)


def require(arguments, deadline, grace=30):
    code, killed = launch(arguments, deadline, grace)
    if code or killed:
        raise RuntimeError(f'{arguments[1]} did not complete (exit {code}). Saved checkpoints are retained.')


def report(args, cache, deadline):
    command = ['-m', 'gpu.final_metrics', '--output', str(args.output), '--cache', str(cache)]
    if args.seed17_only:
        command.append('--seed17-only')
    require(command, deadline, grace=5)


def run(args, deadline):
    output, cache = args.output, args.cache
    protocol_path = output / 'protocol.json'
    saved = read(protocol_path) if protocol_path.exists() else None
    selected = jobs(args.seed17_only)
    if args.install:
        require(['-m', 'pip', 'install', '-q', '-r', 'gpu/requirements-colab.txt'], deadline - EXPORT_RESERVE)
    if saved is not None and all(find_fit(output, saved, job) is not None for job in selected):
        snapshot = output / 'inputs'
        for name in ('profiles.npz', 'splits.json'):
            if sha256(snapshot / name) != saved['input_hashes'][name]:
                raise ValueError(f'Changed scoring input: {name}')
        report(args, snapshot, deadline)
        return
    cache.mkdir(parents=True, exist_ok=True)
    if saved is not None:
        for name, digest in saved['input_hashes'].items():
            copy_verified(output / 'inputs' / name, cache / name, digest)
    require(['-m', 'gpu.prepare', '--cache', str(cache), '--device', 'cuda', '--priors', 'depmap'],
            deadline - EXPORT_RESERVE)
    manifest = lock_inputs(cache, output, saved)
    if args.interim and all(not (output / fit_name(job)).exists() for job in jobs()[:2]):
        import_interim(output, args.interim, manifest)
    pending = [job for job in selected if find_fit(output, manifest, job) is None]
    if args.finish_last_fit and pending and pending != selected[-1:]:
        raise ValueError('Only the final seed-17 fit can use the extra hour.')
    if pending:
        benchmark = output / 'session_benchmark.json'
        require(['-m', 'gpu.benchmark', '--cache', str(cache), '--output', str(benchmark),
                 '--batch-size', str(SETTINGS['batch_size']), '--amp', SETTINGS['amp']],
                min(time.time() + 300, deadline - EXPORT_RESERVE), grace=15)
        timings = read(benchmark)
        minutes = sum(r['seconds_per_step'] for r in timings['models']) * timings['steps_per_epoch'] * EPOCHS / 120
        print(f'{len(pending)} of {len(selected)} fits remain. Estimated {minutes:.0f} min per fit '
              f'on {timings["device"]}; completed matched splits are scored at each stop.', flush=True)
    for job in pending:
        split, seed, prior, aggregation = job
        now = time.time()
        end = min(deadline - EXPORT_RESERVE, now + 3 * 3600)
        if end - now < 360:
            break
        folder = output / fit_name(job)
        print(f'Starting or resuming {folder.name}', flush=True)
        command = ['-m', 'gpu.train', '--cache', str(cache), '--output', str(folder),
                   '--profile', 'upstream', '--split', str(split), '--seed', str(seed), '--prior', prior,
                   '--aggregation', aggregation, '--epochs', str(EPOCHS), '--hidden', str(SETTINGS['hidden']),
                   '--batch-size', str(SETTINGS['batch_size']), '--amp', SETTINGS['amp'],
                   '--max-hours', str((end - now) / 3600), '--deadline-epoch', str(end - 5),
                   '--checkpoint-seconds', '300']
        code, killed = launch(command, end, grace=90)
        if killed or code == 75:
            print('Session stop reached. Resume with the same Drive folder.', flush=True)
            break
        if code or not completed(folder, expected_config(manifest, job, 'upstream')):
            raise RuntimeError(f'{folder.name} did not produce a valid completed fit (exit {code}).')
    if deadline - time.time() > 5:
        report(args, cache, deadline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=ROOT / 'gpu/cache')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--interim', type=Path, help='Optional read-only folder with archived interim fits')
    parser.add_argument('--session-hours', type=float, default=10.)
    parser.add_argument('--seed17-only', action='store_true', help='Stop after the ten seed-17 fits')
    parser.add_argument('--finish-last-fit', action='store_true',
                        help='Opt into one extra hour to finish the existing last seed-17 fit')
    parser.add_argument('--install', action='store_true', help='Install Colab dependencies inside the timed session')
    args = parser.parse_args()
    if not .25 <= args.session_hours <= 11:
        parser.error('--session-hours must be between 0.25 and 11')
    args.output.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha256(str(args.output.resolve()).encode()).hexdigest()
    with (Path(tempfile.gettempdir()) / f'ml4fg-final-{name}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        now = time.time()
        if args.finish_last_fit:
            ledger = last_fit_ledger(args.output, now)
            session = reserve(ledger, LAST_FIT_SECONDS, now, LAST_FIT_SECONDS)
        else:
            ledger = args.output / 'session_budget.json'
            session = reserve(ledger, args.session_hours * 3600, now)
        if session is None:
            print('The shared budget has no time for another session.', flush=True)
            return
        if args.finish_last_fit:
            print(f'Final-fit allowance: {session["reserved_seconds"] / 60:.0f} minutes.', flush=True)

        def stop(_number, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, stop)
        os.environ['PYTHONUNBUFFERED'] = '1'
        try:
            scope = args.output / 'execution_scope.json'
            if args.seed17_only and not scope.exists():
                atomic_json(dict(seed17_only=True, planned_fits=10, set_epoch=time.time(),
                                 control_commit=provenance()['commit']), scope)
            if scope.exists():
                args.seed17_only = read(scope)['seed17_only']
            if args.finish_last_fit:
                args.seed17_only = True
            run(args, session['deadline'] - 60)
        finally:
            settle(ledger, session, time.time())


if __name__ == '__main__':
    main()
