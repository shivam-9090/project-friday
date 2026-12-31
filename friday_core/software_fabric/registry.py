"""Availability-aware registry for typed local-software manifests."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .models import Capability, ProviderManifest


class SoftwareRegistry:
    def __init__(self, manifests=()):
        self._providers: dict[str, ProviderManifest] = {}
        self._capabilities: dict[str, tuple[str, Capability]] = {}
        for manifest in manifests:
            self.register(manifest)

    def register(self, manifest: ProviderManifest | dict) -> None:
        parsed = manifest if isinstance(manifest, ProviderManifest) else ProviderManifest.model_validate(manifest)
        if parsed.id in self._providers:
            raise ValueError(f"duplicate provider ID: {parsed.id}")
        duplicate = next((cap.id for cap in parsed.capabilities if cap.id in self._capabilities), None)
        if duplicate:
            raise ValueError(f"duplicate capability ID: {duplicate}")
        self._providers[parsed.id] = parsed
        for capability in parsed.capabilities:
            self._capabilities[capability.id] = (parsed.id, capability)

    def provider(self, provider_id: str) -> ProviderManifest | None:
        return self._providers.get(provider_id)

    def set_provider_availability(self, provider_id: str, available: bool) -> None:
        provider = self._providers[provider_id]
        self._providers[provider_id] = provider.model_copy(update={"available": available})

    def resolve(self, capability_id: str) -> tuple[ProviderManifest, Capability] | None:
        resolved = self._capabilities.get(capability_id)
        if resolved is None:
            return None
        provider_id, capability = resolved
        return self._providers[provider_id], capability

    def capabilities_for(self, operation: str) -> list[tuple[ProviderManifest, Capability]]:
        candidates = []
        for provider_id, capability in self._capabilities.values():
            provider = self._providers[provider_id]
            if provider.available and capability.operation == operation:
                candidates.append((provider, capability))
        return sorted(candidates, key=lambda item: (item[0].id, item[1].id))

    def providers(self) -> tuple[ProviderManifest, ...]:
        return tuple(self._providers[key] for key in sorted(self._providers))

    @classmethod
    def from_directory(
        cls, directory: str | Path, *, discover_availability: bool = True
    ) -> "SoftwareRegistry":
        registry = cls()
        root = Path(directory)
        if not root.exists():
            return registry
        paths = (*root.glob("*.json"), *root.glob("*.yaml"), *root.glob("*.yml"))
        for path in sorted(paths):
            text = path.read_text(encoding="utf-8")
            if path.suffix == ".json":
                payload = json.loads(text)
            else:
                try:
                    import yaml
                except ImportError as exc:
                    raise RuntimeError("PyYAML is required to load YAML software manifests") from exc
                payload = yaml.safe_load(text)
            manifest = ProviderManifest.model_validate(payload)
            if discover_availability and manifest.control_method == "cli":
                commands = [manifest.executable] if manifest.executable else []
                commands.extend(cap.entrypoint for cap in manifest.capabilities if cap.entrypoint)
                available = bool(commands) and all(shutil.which(command) for command in commands)
                executable = shutil.which(manifest.executable) if manifest.executable else None
                manifest = manifest.model_copy(update={
                    "available": available,
                    "executable": executable or manifest.executable,
                })
            registry.register(manifest)
        return registry
