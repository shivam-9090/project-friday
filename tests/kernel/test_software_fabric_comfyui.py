from __future__ import annotations

from types import SimpleNamespace

import pytest

from friday_core.software_fabric.adapters import ComfyUIAdapter


class Response:
    def __init__(self, payload=None, content=b"", status=200):
        self._payload, self.content, self.status_code = payload, content, status
    def json(self): return self._payload
    def raise_for_status(self):
        if self.status_code >= 400: raise RuntimeError(self.status_code)


class Client:
    def get(self, path, **kwargs):
        if path == "/system_stats": return Response({})
        if path.startswith("/history/"):
            prompt_id = path.rsplit("/", 1)[-1]
            return Response({prompt_id: {"outputs": {"9": {"images": [{
                "filename": "result.png", "subfolder": "", "type": "output"
            }]}}}})
        if path == "/view": return Response(content=b"\x89PNG\r\n\x1a\nverified")
        raise AssertionError(path)
    def post(self, path, **kwargs):
        assert path == "/prompt"
        return Response({"prompt_id": kwargs["json"]["prompt_id"]})


def test_comfyui_is_loopback_only():
    with pytest.raises(ValueError, match="loopback"):
        ComfyUIAdapter("http://192.168.1.4:8188", client=Client())


def test_bounded_workflow_is_submitted_and_image_verified(tmp_path):
    adapter = ComfyUIAdapter(client=Client())
    evidence = adapter.execute(
        "comfy.workflow.submit",
        {"workflow": {"1": {"class_type": "Example", "inputs": {}}}},
        workspace=tmp_path, run_id="prompt-1", timeout_seconds=2,
    )
    assert evidence.success
    output = tmp_path / "comfyui-output" / "000-result.png"
    assert output.read_bytes().startswith(b"\x89PNG")
    assert evidence.verification["outputs"] == [str(output)]


def test_workflow_and_output_path_are_bounded(tmp_path):
    adapter = ComfyUIAdapter(client=Client())
    with pytest.raises(ValueError, match="non-empty"):
        adapter.execute("comfy.workflow.submit", {"workflow": {}}, workspace=tmp_path)
    with pytest.raises(ValueError, match="node limit"):
        adapter.execute(
            "comfy.workflow.submit", {"workflow": {str(i): {} for i in range(513)}},
            workspace=tmp_path,
        )
    with pytest.raises(ValueError, match="inside workspace"):
        adapter.execute(
            "comfy.workflow.submit", {"workflow": {"1": {}}, "output_dir": "../escape"},
            workspace=tmp_path,
        )
