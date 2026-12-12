"""Shared scan / scoring / move logic used by both the CLI and the GUI."""
import csv
import os
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

from .fitsio import read_header
from .metrics import analyze_file
from .rules import RuleSet
from .scoring import _limits, evaluate, group_key, severity

DEFAULT_WORKERS = 6
_CALIB_WORDS = ('DARK', 'FLAT', 'BIAS')


def _background_mode():
    """Worker initializer: low CPU + I/O + memory priority so scanning never makes the PC sluggish."""
    if os.name == 'nt':
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00100000)  # PROCESS_MODE_BACKGROUND_BEGIN
    else:
        os.nice(10)


def _worker(path, preview_path, osc):
    m, prev = analyze_file(path, osc)
    np.save(preview_path, prev)
    return m


def is_light(path):
    """Light frame per the IMAGETYP header; if that keyword is missing, anything inside a
    DARK/FLAT/BIAS-named folder is treated as calibration. None: header unreadable (e.g. the file
    is still being copied), so decide later."""
    try:
        t = read_header(path)[0].get('IMAGETYP')
    except Exception:
        return None
    if t is None:
        dirs = os.path.dirname(os.path.abspath(path)).upper().replace('\\', '/').split('/')
        return not any(w in d for d in dirs for w in _CALIB_WORDS)
    t = t.upper()
    return 'LIGHT' in t or t in ('', 'OBJECT')


def looks_osc(path):
    """True if the FITS header declares a Bayer (colour) sensor."""
    try:
        return bool(read_header(path)[0].get('BAYERPAT'))
    except Exception:
        return False


def pending_lights(store, force=False, files=None, on_progress=None, keep_old=False):
    """Light frames that still need measuring (new, changed, or measured in the other mono/OSC mode).
    force=True: every frame (full rescan: re-measure and rebuild all previews).
    keep_old=True: leave frames alone that only an older NightSift version measured.
    on_progress(done, total) is called while file headers are being checked."""
    if force:
        store.skipped.clear()          # re-check calibration frames too
    if files is None:
        files = store.discover(include_rejected=True)
    todo = [f for f in files if force or (not store.is_current(f, any_version=keep_old) and not store.is_skipped(f))]
    lights = []
    for i, f in enumerate(todo):
        light = is_light(f)
        if light:
            lights.append(f)
        elif light is not None:
            store.skip(f)   # remember calibration frames so we never re-read their headers
        if on_progress and (i % 25 == 0 or i == len(todo) - 1):
            on_progress(i + 1, len(todo))
    return lights


def detect_osc(store, lights):
    """First scan of a project: set colour mode from the first light's header (BAYERPAT)."""
    if 'osc' not in store.config and lights:
        store.config['osc'] = looks_osc(lights[0])
        store.save('config')
    return store.osc


def scan_iter(store, workers=DEFAULT_WORKERS, cancelled=lambda: False, force=False, on_phase=None,
              paused=lambda: False, keep_old=False):
    """Measure pending frames (all frames if force). Yields (done, total, path, error_or_None) after
    each frame; metrics land in store.metrics as they arrive, replacing old values one by one, so a
    cancelled rescan leaves the not-yet-reached frames with their previous results.

    While paused() is true no new frame is started; the few being read are finished and the workers
    then wait idle. keep_old: see pending_lights.

    on_phase(phase, a, b) reports what happens before measuring starts:
      ('files', paths_list, None)  - discovery done (all FITS in project + reject folder)
      ('check', done, total)       - reading headers to pick out the light frames
      ('osc', is_osc, None)        - colour mode decided (first scan of a project)
      ('measure', 0, total)        - measuring starts
    and during it:
      ('paused', done, total)      - paused, and the frames being read are finished"""
    phase = on_phase or (lambda *a: None)
    files = store.discover(include_rejected=True)
    phase('files', files, None)
    if cancelled():
        return
    n_skipped = len(store.skipped)
    todo = pending_lights(store, force, files, lambda d, t: phase('check', d, t), keep_old)
    phase('osc', detect_osc(store, todo), None)
    if not todo or cancelled():
        if len(store.skipped) != n_skipped:   # nothing measured: only new calibration frames to remember
            store.save('skipped')
        return
    phase('measure', 0, len(todo))
    osc, done, last_save = store.osc, 0, time.perf_counter()
    with ProcessPoolExecutor(workers, initializer=_background_mode) as ex:
        # frames are handed out a few at a time (enough to keep every worker busy), so a pause or stop
        # takes effect as soon as those few are done
        queue, futs, idle = deque(todo), {}, False
        try:
            while (queue or futs) and not cancelled():
                failed = []
                while queue and len(futs) < workers + 2 and not paused():
                    f = queue.popleft()
                    try:
                        futs[ex.submit(_worker, f, store.preview_path(os.path.basename(f)), osc)] = f
                    except Exception as e:       # the pool broke (e.g. a worker was killed): report, don't hang
                        failed.append((f, repr(e)))
                        break
                if not futs and not failed:      # paused, and nothing is being read any more
                    if not idle:
                        idle = True
                        store.save('metrics', 'skipped')
                        phase('paused', done, len(todo))
                    time.sleep(0.1)
                    continue
                idle = False
                ready = wait(futs, timeout=0.5, return_when=FIRST_COMPLETED).done if futs else ()
                results = failed
                for fu in ready:
                    path, err = futs.pop(fu), None
                    try:
                        m = fu.result()
                        with store.lock:
                            store.metrics[os.path.basename(path)] = m
                    except Exception as e:
                        err = repr(e)
                    results.append((path, err))
                for path, err in results:
                    done += 1
                    yield done, len(todo), path, err
                if time.perf_counter() - last_save > 30:
                    store.save('metrics', 'skipped')
                    last_save = time.perf_counter()
            if futs:                             # stopped: keep the results of the frames being read
                ex.shutdown(wait=True, cancel_futures=True)
                for fu, path in futs.items():
                    if not fu.cancelled() and fu.exception() is None:
                        with store.lock:
                            store.metrics[os.path.basename(path)] = fu.result()
                        done += 1
                        yield done, len(todo), path, None
        finally:
            store.save('metrics', 'skipped')


def project_rules(store):
    """The project's own expressions (config.json 'rules') as a RuleSet, or None if it has none."""
    spec = store.config.get('rules')
    return RuleSet(spec) if spec else None


def _severity(m, med, limits, tier, reasons, rules):
    """scoring.severity, in step with the tier when the user's rules changed it: a frame flagged only by
    a rule sits at that tier's limit, and checks that are switched off do not count."""
    v = severity(m, med, limits)
    if not rules or v == float('inf'):
        return v
    if not rules.builtin:
        v = float('nan')
    if any(r.startswith('rule: ') for r in reasons):
        floor = 1.0 if tier == 'reject' else 0.0
        v = max(v, floor) if np.isfinite(v) else floor
    return v


def build_frames(store, strictness, paths=None):
    """Frames present on disk (incl. the reject folder), with metrics + tier, in display order.
    paths: {basename: path} if already known (the GUI passes its list, so it never walks the disk)."""
    if paths is None:
        paths = {os.path.basename(p): p for p in store.discover(include_rejected=True)}
    with store.lock:
        ms = [m for n, m in store.metrics.items() if n in paths]
    rules = project_rules(store)
    result, stats = evaluate(ms, strictness, rules)
    limits = _limits(strictness)
    frames = []
    for m in ms:
        n = os.path.basename(m['file'])
        tier, reasons = result[n]
        g = group_key(m)
        frames.append(dict(name=n, path=paths[n], metrics=m, group=g, tier=tier, reasons=reasons,
                           severity=_severity(m, stats[g], limits, tier, reasons, rules)))
    frames.sort(key=lambda f: (f['group'], f['metrics'].get('date', ''), f['name']))
    return frames, stats


def write_candidates(store, frames):
    """CSV of every flagged frame (what would be moved + suspects), for checking by hand."""
    path = os.path.join(store.dir, 'rejects.csv')
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['action', 'tier', 'reasons', 'time', 'group', 'stars', 'hfr', 'elong', 'sky', 'file'])
        for f in frames:
            rej, d = store.is_rejected(f), store.decisions.get(f['name'])
            if f['tier'] == 'ok' and not d:
                continue
            action = ('reject' if rej else 'keep') + (' (you)' if d else '')
            m = f['metrics']
            w.writerow([action, f['tier'], '; '.join(f['reasons']), m.get('date', '')[:19], f['group'],
                        m.get('nstars'), round(m.get('hfr') or 0, 2), round(m.get('elong') or 0, 3),
                        round(m.get('bg') or 0), f['path']])
    return path


def frame_status(store, f):
    """'reject' / 'suspect' / 'ok', with the user's decisions applied (same as the GUI counts)."""
    if store.is_rejected(f):
        return 'reject'
    return 'suspect' if f['tier'] == 'suspect' else 'ok'


def integration_by_filter(store, frames):
    """{filter: {'ok': s, 'suspect': s, 'reject': s}} of summed exposure seconds, plus a 'total' row."""
    out = {}
    for f in frames:
        m = f['metrics']
        row = out.setdefault(m.get('filter') or '?', dict(ok=0.0, suspect=0.0, reject=0.0))
        row[frame_status(store, f)] += m.get('exptime') or 0
    total = dict(ok=0.0, suspect=0.0, reject=0.0)
    for row in out.values():
        for k in total:
            total[k] += row[k]
    out = dict(sorted(out.items()))
    out['total'] = total
    return out


def fmt_duration(s):
    """Seconds as '3h 05m', '12m 30s' or '45s'."""
    s = int(round(s))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f'{h}h {m:02d}m'
    return f'{m}m {sec:02d}s' if m else f'{sec}s'


def plan_moves(store, frames):
    """(to_move, to_restore): frames whose location does not match their reject/keep status."""
    to_move = [f for f in frames if store.is_rejected(f) and not store.in_reject_dir(f['path'])]
    to_restore = [f for f in frames if not store.is_rejected(f) and store.in_reject_dir(f['path'])]
    return to_move, to_restore


def execute_moves(store, to_move, to_restore):
    """Move files (never delete). Updates each frame's 'path'. Returns list of (name, error)."""
    errors = []
    for f, fn in [(f, store.move_to_rejected) for f in to_move] + [(f, store.restore) for f in to_restore]:
        try:
            f['path'] = fn(f['path'])
        except OSError as e:
            errors.append((f['name'], repr(e)))
    return errors
