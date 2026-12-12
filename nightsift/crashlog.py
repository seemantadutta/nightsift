"""Log file for the desktop app. It runs under pythonw.exe, which has no console, so without this an
error or a crash leaves no trace.

Written to %LOCALAPPDATA%/NightSift/nightsift.log (~/.nightsift on other systems):
  - Python errors nobody caught, in any thread
  - Qt warnings and fatal errors; a Qt fatal error ends the app at once, so the Python stack of every
    thread is written first
  - hard crashes (access violation ...), through faulthandler
It stays on this PC: nothing is sent anywhere."""
import faulthandler
import os
import platform
import sys
import threading
import time
import traceback

MAX_BYTES = 1_000_000        # a bigger log is moved to nightsift.log.old at the next start
_file = None                 # stays open: faulthandler writes to it while the process is going down


def log_dir():
    base = os.environ.get('LOCALAPPDATA')
    return os.path.join(base, 'NightSift') if base else os.path.join(os.path.expanduser('~'), '.nightsift')


def log_path():
    return os.path.join(log_dir(), 'nightsift.log')


def write(text):
    if _file is None:
        return
    try:
        _file.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} [{os.getpid()}] {text.rstrip()}\n')
        _file.flush()
    except (OSError, ValueError):
        pass                 # logging must never be what breaks the app


def _error(kind, value, tb, where=''):
    write(f'ERROR{where}\n' + ''.join(traceback.format_exception(kind, value, tb)))


def _excepthook(kind, value, tb):
    _error(kind, value, tb)
    if sys.stderr is not None:
        sys.__excepthook__(kind, value, tb)


def _thread_excepthook(args):
    if args.exc_type is not SystemExit:
        _error(args.exc_type, args.exc_value, args.exc_traceback,
               f' in thread {args.thread.name if args.thread else "?"}')


def _qt_message(kind, context, text):
    from PySide6.QtCore import QtMsgType
    write(f'Qt {kind.name.removeprefix("Qt").removesuffix("Msg").lower()}: {text}')
    if kind == QtMsgType.QtFatalMsg and _file is not None:
        faulthandler.dump_traceback(_file, all_threads=True)
    if sys.stderr is not None:
        print(text, file=sys.stderr, flush=True)


def install():
    """Start logging. Call once, before the QApplication is created."""
    global _file
    from PySide6 import __version__ as pyside
    from PySide6.QtCore import qInstallMessageHandler
    from . import __version__
    path = log_path()
    try:
        os.makedirs(log_dir(), exist_ok=True)
        if os.path.exists(path) and os.path.getsize(path) > MAX_BYTES:
            os.replace(path, path + '.old')
    except OSError:
        pass                 # e.g. a second window has it open: just keep appending
    try:
        _file = open(path, 'a', encoding='utf-8', errors='replace')
    except OSError:
        return               # no log, but the app still starts
    write(f'--- NightSift {__version__} started · Python {platform.python_version()} · PySide6 {pyside} · '
          f'{platform.platform()}')
    faulthandler.enable(_file, all_threads=True)
    sys.excepthook = _excepthook
    threading.excepthook = _thread_excepthook
    qInstallMessageHandler(_qt_message)
