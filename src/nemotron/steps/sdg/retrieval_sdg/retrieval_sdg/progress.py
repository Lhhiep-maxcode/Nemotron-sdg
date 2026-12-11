"""Unbuffered stage messages and progress shared by the CLI and offline stages."""

from contextlib import contextmanager
import sys
import threading
import time

from tqdm import tqdm


def log(message):
    tqdm.write(str(message), file=sys.stderr)
    sys.stderr.flush()


def progress_bar(*args, enabled=True, **kwargs):
    return tqdm(*args, disable=not enabled, file=sys.stderr, dynamic_ncols=True,
                mininterval=0.5, ascii=True, **kwargs)


@contextmanager
def activity(label, enabled=True):
    """Report opaque library operations without inventing record-level progress."""
    started = time.monotonic()
    stopped = threading.Event()

    def heartbeat():
        last_report = started
        while not stopped.wait(1):
            status.refresh()
            now = time.monotonic()
            if now - last_report >= 30:
                log(f"[{label}] still running ({now - started:.0f}s)")
                last_report = now

    if enabled:
        log(f"[{label}] starting")
        status = progress_bar(desc=label, bar_format="{desc} | elapsed {elapsed}")
        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
    try:
        yield
    except BaseException:
        if enabled:
            log(f"[{label}] interrupted or failed after {time.monotonic() - started:.1f}s")
        raise
    else:
        if enabled:
            log(f"[{label}] finished in {time.monotonic() - started:.1f}s")
    finally:
        stopped.set()
        if enabled:
            thread.join()
            status.close()
