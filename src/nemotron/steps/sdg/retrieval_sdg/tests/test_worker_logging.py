from pathlib import Path
import subprocess
import sys


def test_worker_http_logs_survive_closed_redirected_stderr(tmp_path):
    log_path = tmp_path / "worker.log"
    program = r'''
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import io
import logging
import sys
import threading
import httpx
from retrieval_sdg.execution import _configure_worker_logging

release = threading.Event()
temporary_stderr = io.StringIO()

def request(index):
    assert release.wait(5)
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={}))) as client:
        client.post("http://mock.test/chat/completions")
    logging.getLogger("httpx2").info("late request %d", index)

pool = ThreadPoolExecutor(max_workers=4)
with redirect_stderr(temporary_stderr), redirect_stdout(temporary_stderr):
    _configure_worker_logging(sys.argv[1])
    # Simulate an older DD constructor replacing the root handler with a
    # StreamHandler bound to temporary stderr. The worker takes ownership back.
    logging.basicConfig(force=True, level=logging.INFO,
                        handlers=[logging.StreamHandler(temporary_stderr)])
    _configure_worker_logging(sys.argv[1])
    futures = [pool.submit(request, index) for index in range(4)]
temporary_stderr.close()
release.set()
for future in futures:
    future.result()
pool.shutdown()
logging.getLogger("httpx2").warning("warning remains visible")
try:
    raise RuntimeError("real generation failure")
except RuntimeError:
    logging.getLogger("data_designer").exception("error remains visible")
logging.shutdown()
'''
    result = subprocess.run([sys.executable, "-c", program, str(log_path)],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Logging error" not in result.stderr
    assert "closed file" not in result.stderr
    messages = log_path.read_text(encoding="utf-8")
    assert messages.count('HTTP Request: POST http://mock.test/chat/completions "HTTP/1.1 200 OK"') == 4
    assert messages.count("late request") == 4
    assert "warning remains visible" in messages
    assert "error remains visible" in messages and "RuntimeError: real generation failure" in messages
