"""Safe FFmpeg/ffprobe adapter using argument vectors and verified outputs."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ..models import SoftwareExecutionEvidence


class PathScopeError(ValueError):
    pass


@dataclass(frozen=True)
class CommandResult:
    command: tuple[str, ...]
    return_code: int | None
    stdout: str
    stderr: str
    started_at: datetime
    completed_at: datetime
    timed_out: bool = False


class FFmpegAdapter:
    provider_id = "ffmpeg"
    capabilities = frozenset({
        "ffprobe.media.inspect", "ffmpeg.media.transcode", "ffprobe.media.verify",
    })
    _VIDEO_CODECS = frozenset({"copy", "libx264", "libx265", "libvpx-vp9", "libaom-av1"})
    _AUDIO_CODECS = frozenset({"copy", "aac", "libopus", "libmp3lame", "none"})

    def __init__(self, *, process_registry: Any = None):
        self._process_registry = process_registry
        self._active: dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _workspace(path: str | Path) -> Path:
        workspace = Path(path).expanduser().resolve(strict=True)
        if not workspace.is_dir():
            raise PathScopeError(f"workspace is not a directory: {workspace}")
        return workspace

    @staticmethod
    def _inside(workspace: Path, path: Path) -> bool:
        try:
            path.relative_to(workspace)
            return True
        except ValueError:
            return False

    def _input_path(self, workspace: Path, value: str) -> Path:
        path = Path(value)
        path = path if path.is_absolute() else workspace / path
        resolved = path.expanduser().resolve(strict=True)
        if not self._inside(workspace, resolved) or not resolved.is_file():
            raise PathScopeError(f"input must be a regular file inside workspace: {value}")
        return resolved

    def _output_path(self, workspace: Path, value: str) -> Path:
        path = Path(value)
        path = path if path.is_absolute() else workspace / path
        if path.is_symlink():
            raise PathScopeError(f"output cannot be a symbolic link: {value}")
        parent = path.expanduser().parent.resolve(strict=True)
        resolved = parent / path.name
        if not self._inside(workspace, resolved) or resolved.name in {"", ".", ".."}:
            raise PathScopeError(f"output must stay inside workspace: {value}")
        if resolved.exists():
            if not resolved.is_file():
                raise PathScopeError(f"existing output is not a regular file: {value}")
            if resolved.stat().st_nlink > 1:
                raise PathScopeError(f"output cannot have multiple hard links: {value}")
        return resolved

    def execute(
        self,
        capability_id: str,
        arguments: dict[str, Any],
        *,
        workspace: str | Path,
        run_id: str | None = None,
        timeout_seconds: int = 120,
    ) -> SoftwareExecutionEvidence:
        if capability_id not in self.capabilities:
            raise ValueError(f"unsupported FFmpeg capability: {capability_id}")
        root = self._workspace(workspace)
        run_id = run_id or uuid.uuid4().hex[:12]
        if capability_id == "ffprobe.media.inspect":
            return self._inspect(arguments, root, run_id, timeout_seconds, capability_id)
        if capability_id == "ffprobe.media.verify":
            return self._inspect(arguments, root, run_id, timeout_seconds, capability_id)
        return self._transcode(arguments, root, run_id, timeout_seconds)

    def _probe_command(self, path: Path) -> tuple[str, ...]:
        return (
            "/usr/bin/ffprobe", "-v", "error", "-show_format", "-show_streams",
            "-of", "json", str(path),
        )

    @staticmethod
    def _probe_verification(result: CommandResult) -> tuple[bool, dict[str, Any], str | None]:
        if result.return_code != 0:
            return False, {}, result.stderr.strip() or "ffprobe failed"
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            return False, {}, f"ffprobe returned invalid JSON: {exc}"
        streams = payload.get("streams") or []
        media_format = payload.get("format") or {}
        verified = bool(streams) and bool(media_format.get("format_name"))
        summary = {
            "format_name": media_format.get("format_name"),
            "duration": media_format.get("duration"),
            "size": media_format.get("size"),
            "stream_count": len(streams),
            "stream_types": [stream.get("codec_type") for stream in streams],
        }
        return verified, summary, None if verified else "media has no readable streams or format"

    def _inspect(self, arguments, workspace, run_id, timeout, capability_id):
        input_path = self._input_path(workspace, str(arguments.get("input", "")))
        result = self._run_process(self._probe_command(input_path), run_id, timeout)
        verified, verification, error = self._probe_verification(result)
        return self._evidence(
            result, run_id, capability_id,
            "media.inspect" if capability_id.endswith("inspect") else "media.verify",
            workspace, verified, verification, error,
        )

    def _transcode(self, arguments, workspace, run_id, timeout):
        input_path = self._input_path(workspace, str(arguments.get("input", "")))
        output_path = self._output_path(workspace, str(arguments.get("output", "")))
        if input_path == output_path:
            raise PathScopeError("transcode output must differ from input")
        overwrite = bool(arguments.get("overwrite", False))
        if output_path.exists() and not overwrite:
            raise FileExistsError(f"output already exists: {output_path}")
        video_codec = str(arguments.get("video_codec", "libx264"))
        audio_codec = str(arguments.get("audio_codec", "aac"))
        if video_codec not in self._VIDEO_CODECS:
            raise ValueError(f"video codec is not allowed: {video_codec}")
        if audio_codec not in self._AUDIO_CODECS:
            raise ValueError(f"audio codec is not allowed: {audio_codec}")

        command = [
            "/usr/bin/ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-y" if overwrite else "-n", "-i", str(input_path), "-c:v", video_codec,
        ]
        if audio_codec == "none":
            command.append("-an")
        else:
            command.extend(("-c:a", audio_codec))
        command.append(str(output_path))
        result = self._run_process(tuple(command), run_id, timeout)
        verified = False
        verification: dict[str, Any] = {"output": str(output_path)}
        error = (result.stderr.strip() or "ffmpeg failed") if result.return_code != 0 else None
        if result.return_code == 0 and output_path.is_file() and output_path.stat().st_size > 0:
            probe = self._run_process(self._probe_command(output_path), run_id, min(timeout, 30))
            verified, probe_summary, probe_error = self._probe_verification(probe)
            verification.update(probe_summary)
            verification["verification_command"] = list(probe.command)
            error = probe_error
        elif result.return_code == 0:
            error = "ffmpeg returned success but output file is missing or empty"
        return self._evidence(
            result, run_id, "ffmpeg.media.transcode", "media.transcode",
            workspace, verified, verification, error,
        )

    def _run_process(self, command: tuple[str, ...], run_id: str, timeout: int) -> CommandResult:
        started = datetime.utcnow()
        process = subprocess.Popen(
            list(command), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, shell=False, start_new_session=True,
        )
        with self._lock:
            self._active[run_id] = process
        if self._process_registry is not None:
            self._process_registry.register_process(run_id, process)
        timed_out = False
        try:
            try:
                stdout, stderr = process.communicate(timeout=max(1, int(timeout)))
            except subprocess.TimeoutExpired:
                timed_out = True
                self._terminate_group(process)
                stdout, stderr = process.communicate()
                stderr = (stderr or "") + f"\nprocess timed out after {timeout}s"
        finally:
            if self._process_registry is not None:
                self._process_registry.unregister_process(run_id, process)
            with self._lock:
                self._active.pop(run_id, None)
        return CommandResult(
            command, process.returncode, stdout or "", stderr or "",
            started, datetime.utcnow(), timed_out,
        )

    @staticmethod
    def _terminate_group(process: subprocess.Popen) -> None:
        try:
            if os.name != "nt" and hasattr(os, "killpg"):
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            else:
                process.kill()
        except Exception:  # noqa: BLE001
            process.kill()

    def cancel(self, run_id: str) -> bool:
        with self._lock:
            process = self._active.get(run_id)
        if process is None:
            return False
        self._terminate_group(process)
        return True

    @staticmethod
    def _evidence(result, run_id, capability_id, operation, workspace, verified, verification, error):
        return SoftwareExecutionEvidence(
            run_id=run_id, provider_id="ffmpeg", capability_id=capability_id,
            operation=operation, workspace=str(workspace), command=result.command,
            started_at=result.started_at, completed_at=result.completed_at,
            return_code=result.return_code, timed_out=result.timed_out,
            stdout=result.stdout[:16000], stderr=result.stderr[:16000],
            verified=verified, verification=verification, error=error,
        )
