"""One running `minidb --json` program: statements in, one JSON answer per statement out."""
from __future__ import annotations

import json
import os
import selectors
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

from .errors import InterfaceError, OperationalError

_open_files: dict[str, int] = {}
_open_lock = threading.Lock()


def find_binary(binary: str | os.PathLike | None = None) -> str:
    """The minidb program: `binary`, else $MINIDB_BIN, else `minidb` on the PATH."""
    candidate = binary or os.environ.get("MINIDB_BIN") or shutil.which("minidb")
    if not candidate:
        raise InterfaceError(
            "minidb program not found. Build it (git clone https://github.com/pmaxai/minidb && "
            "cd minidb && ./build.sh) and pass binary=..., set MINIDB_BIN, or put it on the PATH."
        )
    path = Path(candidate).expanduser()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise InterfaceError(f"minidb program not found or not executable: {path}")
    return str(path)


class Process:
    """Runs statements one at a time. Thread-safe: one statement runs at a time."""

    def __init__(self, path: str | os.PathLike | None, *, binary: str | os.PathLike | None = None,
                 branch: str | None = None, models: str | os.PathLike | None = None,
                 timeout: float | None = None):
        self.binary = find_binary(binary)
        self.path = None if path in (None, "", ":memory:") else str(Path(path).expanduser().resolve())
        self.timeout = timeout
        self._lock = threading.Lock()
        self._buf = b""
        self._lines_sent = 0  # minidb counts error lines over all input; report them per statement
        if self.path:
            # minidb does not lock its file: a second program on the same file loses changes.
            # Within this Python process at least, refuse a second connection to the same file.
            with _open_lock:
                if self.path in _open_files:
                    raise OperationalError(
                        f"{self.path} is already open in this process. minidb allows one connection per "
                        "database file; share that connection (or a SQLAlchemy engine) instead."
                    )
                _open_files[self.path] = id(self)
        args = [self.binary, "--json"]
        if branch:
            args += ["--branch", branch]
        if self.path:
            args.append(self.path)
        env = dict(os.environ)
        if models:
            env["MINIDB_MODELS"] = str(Path(models).expanduser())
        self._stderr = tempfile.TemporaryFile()
        try:
            self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=self._stderr, env=env)
        except OSError as e:
            self._release_file()
            raise InterfaceError(f"could not start minidb: {e}") from e
        self._out = self.proc.stdout.fileno()
        os.set_blocking(self._out, False)
        self._sel = selectors.DefaultSelector()
        self._sel.register(self._out, selectors.EVENT_READ)

    def run(self, statement: str) -> dict[str, Any]:
        """Send one statement (without its `;`) and return minidb's answer. Error lines count from
        the start of this statement."""
        data = (statement + "\n;\n").encode("utf-8")  # newline first: a trailing -- comment can't hide the ;
        with self._lock:
            first_line = self._lines_sent
            self._lines_sent += statement.count("\n") + 2
            if self.proc.poll() is not None:
                raise OperationalError(self._exit_text())
            try:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError):
                raise OperationalError(self._exit_text()) from None
            line = self._read_line()
        try:
            answer = json.loads(line)
        except ValueError:
            raise InterfaceError(f"minidb gave an answer that is not JSON: {line[:200]!r}") from None
        error = answer.get("error") if isinstance(answer, dict) else None
        if isinstance(error, dict) and isinstance(error.get("line"), int):
            error["line"] = max(1, error["line"] - first_line)
        return answer

    def _read_line(self) -> bytes:
        while b"\n" not in self._buf:
            if not self._sel.select(self.timeout):
                self.close(kill=True)
                raise OperationalError(f"minidb gave no answer within {self.timeout} s and was stopped")
            try:
                chunk = os.read(self._out, 1 << 16)
            except BlockingIOError:
                continue
            if not chunk:
                raise OperationalError(self._exit_text())
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return line

    def _exit_text(self) -> str:
        code = self.proc.wait()
        try:
            self._stderr.seek(0)
            err = self._stderr.read().decode(errors="replace").strip()[-500:]
        except (OSError, ValueError):  # already closed
            err = ""
        return f"minidb stopped (exit code {code})" + (f": {err}" if err else "")

    def _release_file(self):
        if self.path:
            with _open_lock:
                if _open_files.get(self.path) == id(self):
                    del _open_files[self.path]

    @property
    def closed(self) -> bool:
        return self.proc.poll() is not None

    def close(self, kill: bool = False):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            if self.proc.poll() is None:
                if kill:
                    self.proc.kill()
                else:
                    try:
                        self.proc.stdin.close()
                        self.proc.wait(timeout=30)
                    except (OSError, subprocess.TimeoutExpired):
                        self.proc.kill()
                self.proc.wait()
        finally:
            self._sel.close()
            self._stderr.close()
            self._release_file()
