"""Who may reach the control plane, and who may ask for a pairing code."""
from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

from apps.api import main as api


@pytest.fixture(autouse=True)
def real_rules(monkeypatch):
    monkeypatch.setattr(api, "settings", SimpleNamespace(allow_non_tailscale=False))


async def _get(host: str, client: str = "127.0.0.1") -> int:
    transport = httpx.ASGITransport(app=api.app, client=(client, 5000))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as http:
        return (await http.get("/health/live", headers={"host": host})).status_code


@pytest.mark.asyncio
@pytest.mark.parametrize("host", [
    "127.0.0.1:8000", "localhost:8000", "[::1]:8000", "my-pc.tail1234.ts.net", "100.101.102.103:8000",
])
async def test_our_own_names_work(host):
    assert await _get(host) == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["evil.example:8000", "localhost.evil.example", "ts.net.evil.example",
                                  "192.168.1.5:8000", ""])
async def test_a_web_page_cannot_reach_us_under_its_own_domain(host):
    assert await _get(host) == 403


@pytest.mark.asyncio
async def test_the_local_network_is_still_refused():
    assert await _get("localhost:8000", client="192.168.1.20") == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("address", ["100.101.102.103", "192.168.1.20"])
async def test_a_pairing_code_is_only_given_on_this_computer(address):
    request = SimpleNamespace(client=SimpleNamespace(host=address))
    with pytest.raises(HTTPException) as refused:
        await api.create_pairing_code(request, db=None)
    assert refused.value.status_code == 403
