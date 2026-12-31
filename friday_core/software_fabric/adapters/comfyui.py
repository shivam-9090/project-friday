"""Bounded loopback-only ComfyUI workflow adapter."""
from __future__ import annotations

import ipaddress
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx

from ..models import SoftwareExecutionEvidence
from .ffmpeg import PathScopeError


class ComfyUIAdapter:
    provider_id = "comfyui"
    capabilities = frozenset({"comfy.workflow.submit"})

    def __init__(self, base_url: str = "http://127.0.0.1:8188", client=None):
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or parsed.username or parsed.password or not parsed.hostname:
            raise ValueError("ComfyUI URL must be an unauthenticated loopback HTTP endpoint")
        try:
            address = ipaddress.ip_address(parsed.hostname)
            loopback = address.is_loopback
        except ValueError:
            loopback = parsed.hostname == "localhost"
        if not loopback:
            raise ValueError("ComfyUI endpoint must be loopback-only")
        self.base_url = base_url.rstrip("/")
        self.client = client or httpx.Client(
            base_url=self.base_url, trust_env=False,
            timeout=httpx.Timeout(connect=2, read=10, write=10, pool=2),
        )

    def health(self) -> bool:
        try:
            return self.client.get("/system_stats", timeout=1).status_code == 200
        except Exception:
            return False

    def execute(self, capability_id, arguments, *, workspace, run_id=None, timeout_seconds=120):
        if capability_id not in self.capabilities:
            raise ValueError(f"unsupported ComfyUI capability: {capability_id}")
        root = Path(workspace).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise PathScopeError("workspace must be a directory")
        workflow = arguments.get("workflow")
        if not isinstance(workflow, dict) or not workflow:
            raise ValueError("workflow must be a non-empty API-format object")
        encoded = json.dumps(workflow).encode()
        if len(encoded) > 2_000_000 or len(workflow) > 512:
            raise ValueError("workflow exceeds the bounded size or node limit")
        output_dir = root / str(arguments.get("output_dir", "comfyui-output"))
        output_dir = output_dir.resolve(strict=False)
        if root not in output_dir.parents and output_dir != root:
            raise PathScopeError("ComfyUI output directory must stay inside workspace")
        output_dir.mkdir(parents=True, exist_ok=True)

        run_id = run_id or uuid.uuid4().hex[:12]
        started = datetime.utcnow()
        response = self.client.post("/prompt", json={
            "prompt": workflow, "client_id": run_id, "prompt_id": run_id,
        })
        response.raise_for_status()
        submitted = response.json()
        prompt_id = submitted.get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI rejected workflow: {submitted}")
        deadline = time.monotonic() + max(1, timeout_seconds)
        history = None
        while time.monotonic() < deadline:
            poll = self.client.get(f"/history/{prompt_id}")
            poll.raise_for_status()
            payload = poll.json()
            if prompt_id in payload:
                history = payload[prompt_id]
                break
            time.sleep(0.25)
        if history is None:
            raise TimeoutError(f"ComfyUI workflow {prompt_id} did not complete in {timeout_seconds}s")

        saved = []
        for node in (history.get("outputs") or {}).values():
            for image in node.get("images", []):
                params = {key: image.get(key, "") for key in ("filename", "subfolder", "type")}
                download = self.client.get("/view", params=params)
                download.raise_for_status()
                data = download.content
                if len(data) > 64_000_000 or not data.startswith((b"\x89PNG", b"\xff\xd8\xff", b"RIFF")):
                    raise RuntimeError("ComfyUI returned an invalid or oversized image")
                name = Path(str(image.get("filename", "output.png"))).name
                target = output_dir / f"{len(saved):03d}-{name}"
                target.write_bytes(data)
                saved.append(str(target))
        error = None if saved else "workflow completed without verified image outputs"
        return SoftwareExecutionEvidence(
            run_id=run_id, provider_id="comfyui", capability_id=capability_id,
            operation="image.generate", workspace=str(root),
            command=("POST", f"{self.base_url}/prompt"), started_at=started,
            completed_at=datetime.utcnow(), return_code=0, verified=bool(saved),
            verification={"prompt_id": prompt_id, "outputs": saved}, error=error,
        )
