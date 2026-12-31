from __future__ import annotations

import sys
import ipaddress
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add apps/api and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "apps/api"))
sys.path.append(str(ROOT_DIR))

import pytest
from apps.api.main import websocket_endpoint
from friday_core.config import settings
from friday_core.database import run_db_sync


def test_websocket_tailscale_enforcement():
    # Setup mock accept function that raises a sentinel exception when accepted
    async def mock_accept_func():
        raise ValueError("handshake_accepted")

    async def run_tests_async():
        # 1. Test when allow_non_tailscale is True -> accepts connection (calls accept)
        mock_ws = MagicMock()
        mock_ws.client.host = "8.8.8.8"
        mock_ws.accept = mock_accept_func
        
        with patch.object(settings, "allow_non_tailscale", True):
            with pytest.raises(ValueError, match="handshake_accepted"):
                await websocket_endpoint(mock_ws)
                
        # 2. Test when allow_non_tailscale is False and client IP is external (e.g. 8.8.8.8) -> returns early
        mock_ws = MagicMock()
        mock_ws.client.host = "8.8.8.8"
        mock_ws.accept = mock_accept_func
        
        with patch.object(settings, "allow_non_tailscale", False):
            # Should return early without calling accept (thus no ValueError is raised)
            await websocket_endpoint(mock_ws)
            
        # 3. Test when allow_non_tailscale is False but client IP is loopback (127.0.0.1) -> accepts connection
        mock_ws = MagicMock()
        mock_ws.client.host = "127.0.0.1"
        mock_ws.accept = mock_accept_func
        
        with patch.object(settings, "allow_non_tailscale", False):
            with pytest.raises(ValueError, match="handshake_accepted"):
                await websocket_endpoint(mock_ws)

        # 4. Test when allow_non_tailscale is False and client IP is within Tailscale range (100.64.1.2) -> accepts
        mock_ws = MagicMock()
        mock_ws.client.host = "100.64.1.2"
        mock_ws.accept = mock_accept_func
        
        with patch.object(settings, "allow_non_tailscale", False):
            with pytest.raises(ValueError, match="handshake_accepted"):
                await websocket_endpoint(mock_ws)

    run_db_sync(run_tests_async())
