from __future__ import annotations

import json
import subprocess
from datetime import datetime
from types import SimpleNamespace

import pytest

from friday_core.kernel.policy import PolicyDecision, PolicyResult
from friday_core.kernel.models import TurnContext
from friday_core.kernel.runtime import ExecutionKernel
from friday_core.software_fabric import (
    FabricAuthorizationError, ProviderManifest, SoftwareFabricExecutor, SoftwareRegistry,
)
from friday_core.software_fabric.adapters.ffmpeg import (
    CommandResult, FFmpegAdapter, PathScopeError,
)


def _result(command, *, code=0, stdout="", stderr="", timed_out=False):
    now = datetime.utcnow()
    return CommandResult(tuple(command), code, stdout, stderr, now, now, timed_out)


def _registry(risk="R1"):
    return SoftwareRegistry([ProviderManifest(
        id="ffmpeg", name="FFmpeg", control_method="cli", available=True,
        executable="/usr/bin/ffmpeg", capabilities=[{
            "id": "ffmpeg.media.transcode", "operation": "media.transcode",
            "risk": risk, "modes": ("LOCAL",), "requires_workspace": True,
        }],
    )])


def test_inspect_uses_argument_vector_and_returns_verified_metadata(tmp_path, monkeypatch):
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"fixture")
    adapter = FFmpegAdapter()
    commands = []

    def fake_run(command, run_id, timeout):
        commands.append(command)
        return _result(command, stdout=json.dumps({
            "format": {"format_name": "mov,mp4", "duration": "1.0", "size": "7"},
            "streams": [{"codec_type": "video"}],
        }))

    monkeypatch.setattr(adapter, "_run_process", fake_run)
    evidence = adapter.execute(
        "ffprobe.media.inspect", {"input": "clip.mp4"}, workspace=tmp_path,
    )

    assert evidence.success
    assert commands[0][0] == "/usr/bin/ffprobe"
    assert commands[0][-1] == str(media)
    assert evidence.verification["stream_types"] == ["video"]


def test_workspace_escape_and_symlink_escape_are_rejected(tmp_path):
    outside = tmp_path.parent / "outside-media.txt"
    outside.write_text("outside", encoding="utf-8")
    link = tmp_path / "escape.mp4"
    link.symlink_to(outside)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"inside")
    output_link = tmp_path / "output.mp4"
    output_link.symlink_to(outside)
    adapter = FFmpegAdapter()

    with pytest.raises(PathScopeError):
        adapter.execute("ffprobe.media.inspect", {"input": str(outside)}, workspace=tmp_path)
    with pytest.raises(PathScopeError):
        adapter.execute("ffprobe.media.inspect", {"input": "escape.mp4"}, workspace=tmp_path)
    with pytest.raises(PathScopeError):
        adapter.execute(
            "ffmpeg.media.transcode",
            {"input": "source.mp4", "output": "../escaped.mp4"},
            workspace=tmp_path,
        )
    with pytest.raises(PathScopeError, match="symbolic link"):
        adapter.execute(
            "ffmpeg.media.transcode",
            {"input": "source.mp4", "output": "output.mp4", "overwrite": True},
            workspace=tmp_path,
        )


def test_transcode_allowlists_codecs_and_independently_verifies_output(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"input")
    output = tmp_path / "output.mp4"
    adapter = FFmpegAdapter()
    commands = []

    def fake_run(command, run_id, timeout):
        commands.append(command)
        if command[0] == "/usr/bin/ffmpeg":
            output.write_bytes(b"encoded")
            return _result(command)
        return _result(command, stdout=json.dumps({
            "format": {"format_name": "mov,mp4", "duration": "1.0", "size": "7"},
            "streams": [{"codec_type": "video"}, {"codec_type": "audio"}],
        }))

    monkeypatch.setattr(adapter, "_run_process", fake_run)
    evidence = adapter.execute(
        "ffmpeg.media.transcode",
        {"input": "source.mp4", "output": "output.mp4", "video_codec": "libx264"},
        workspace=tmp_path,
    )

    assert evidence.success
    assert len(commands) == 2
    assert commands[0][0] == "/usr/bin/ffmpeg"
    assert commands[1][0] == "/usr/bin/ffprobe"
    assert evidence.verification["stream_count"] == 2

    with pytest.raises(ValueError, match="not allowed"):
        adapter.execute(
            "ffmpeg.media.transcode",
            {"input": "source.mp4", "output": "bad.mp4", "video_codec": "$(bad)"},
            workspace=tmp_path,
        )


def test_executor_requires_kernel_policy_allow(tmp_path):
    class DenyPolicy:
        def check(self, *args, **kwargs):
            return PolicyResult(PolicyDecision.DENY, "blocked by test policy")

    adapter = SimpleNamespace(execute=lambda *args, **kwargs: pytest.fail("adapter must not run"))
    executor = SoftwareFabricExecutor(
        _registry(), {"ffmpeg": adapter}, policy=DenyPolicy(),
    )

    with pytest.raises(FabricAuthorizationError, match="blocked by test policy"):
        executor.execute(
            "ffmpeg.media.transcode", {"input": "a", "output": "b"},
            workspace=tmp_path,
        )


def test_subprocess_is_shell_free_registered_and_unregistered(monkeypatch):
    process = SimpleNamespace(
        pid=1234, returncode=0,
        communicate=lambda timeout=None: ("ok", ""),
    )
    calls = {}

    def fake_popen(command, **kwargs):
        calls["command"] = command
        calls["kwargs"] = kwargs
        return process

    registry = SimpleNamespace(
        registered=[], unregistered=[],
        register_process=lambda run_id, proc: registry.registered.append((run_id, proc)),
        unregister_process=lambda run_id, proc: registry.unregistered.append((run_id, proc)),
    )
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    adapter = FFmpegAdapter(process_registry=registry)

    result = adapter._run_process(("/usr/bin/ffprobe", "file.mp4"), "run-1", 10)

    assert result.return_code == 0
    assert calls["command"] == ["/usr/bin/ffprobe", "file.mp4"]
    assert calls["kwargs"]["shell"] is False
    assert calls["kwargs"]["start_new_session"] is True
    assert registry.registered == [("run-1", process)]
    assert registry.unregistered == [("run-1", process)]


def test_timeout_kills_process_group_and_returns_evidence(monkeypatch):
    class TimedProcess:
        pid = 4321
        returncode = -9
        calls = 0

        def communicate(self, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired("ffmpeg", timeout)
            return "", "killed"

    process = TimedProcess()
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)
    killed = []
    monkeypatch.setattr(FFmpegAdapter, "_terminate_group", staticmethod(lambda proc: killed.append(proc)))

    result = FFmpegAdapter()._run_process(("/usr/bin/ffmpeg",), "run-timeout", 1)

    assert result.timed_out
    assert killed == [process]
    assert "timed out" in result.stderr


def test_execution_kernel_bridge_propagates_mode_context_and_run_id(tmp_path):
    calls = []
    kernel = object.__new__(ExecutionKernel)
    kernel.modes = SimpleNamespace(get_mode=lambda: SimpleNamespace(value="LOCAL"))
    kernel.software_fabric = SimpleNamespace(
        execute=lambda *args, **kwargs: calls.append((args, kwargs)) or "evidence"
    )
    context = TurnContext(source="phone", user_text="please inspect it")

    result = kernel.execute_software_sync(
        "ffprobe.media.inspect", {"input": "clip.mp4"},
        workspace=str(tmp_path), context=context, run_id="run-bridge", timeout_seconds=9,
    )

    assert result == "evidence"
    assert calls[0][0] == ("ffprobe.media.inspect", {"input": "clip.mp4"})
    assert calls[0][1] == {
        "workspace": str(tmp_path), "mode": "LOCAL",
        "user_text": "please inspect it", "source": "phone",
        "run_id": "run-bridge", "timeout_seconds": 9,
    }

    kernel.execute_software_sync(
        "ffprobe.media.inspect", {"input": "clip.mp4"},
        workspace=str(tmp_path), idempotency_key="inspect-clip",
    )
    assert calls[1][1]["idempotency_key"] == "inspect-clip"


def test_executor_records_ledger_before_and_after_execution(tmp_path):
    events = []
    ledger = SimpleNamespace(
        start=lambda **kwargs: events.append(("start", kwargs)) or "ledger-1",
        complete=lambda ledger_id, evidence: events.append(("complete", ledger_id, evidence)),
        fail=lambda *args: events.append(("fail", args)),
    )
    evidence = SimpleNamespace(success=True)
    adapter = SimpleNamespace(
        execute=lambda *args, **kwargs: events.append(("execute", args, kwargs)) or evidence
    )
    executor = SoftwareFabricExecutor(
        _registry(), {"ffmpeg": adapter}, ledger=ledger,
    )
    result = executor.execute(
        "ffmpeg.media.transcode", {"input": "a", "output": "b"}, workspace=tmp_path,
    )
    assert result is evidence
    assert [event[0] for event in events] == ["start", "execute", "complete"]
