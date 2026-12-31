"""Durable Event Bus for Friday.

Persists events to PostgreSQL for catch-up replay, and broadcasts them
real-time via Redis Pub-Sub to sync paired clients and WebSocket sessions.
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional
import uuid

import redis.asyncio as aioredis
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from friday_core.config import settings
from friday_core.database import Event

# Central pub-sub channel for system/conversation events
REDIS_CHANNEL = "friday:events"


class EventBus:
    def __init__(self):
        self.redis_url = settings.redis.url
        self._redis: Optional[aioredis.Redis] = None

    async def get_redis(self) -> aioredis.Redis:
        """Get or initialize active Redis connection."""
        if self._redis is None:
            self._redis = aioredis.from_url(self.redis_url, decode_responses=True)
        return self._redis

    async def publish(
        self,
        event_type: str,
        payload: Dict[str, Any],
        db: AsyncSession,
        device_id: Optional[uuid.UUID] = None,
        conversation_id: Optional[uuid.UUID] = None,
    ) -> int:
        """Persists the event to PostgreSQL and broadcasts it to Redis Pub-Sub.

        Returns the monotonic auto-incremented database ID of the published event.
        """
        # 1. Persist to PostgreSQL
        new_event = Event(
            event_type=event_type,
            payload=payload,
            device_id=device_id,
            conversation_id=conversation_id,
            timestamp=datetime.utcnow()
        )
        db.add(new_event)
        await db.flush()  # Populates new_event.id

        # 2. Prepare payload string for broadcast
        event_data = {
            "id": new_event.id,
            "timestamp": new_event.timestamp.isoformat(),
            "event_type": event_type,
            "device_id": str(device_id) if device_id else None,
            "conversation_id": str(conversation_id) if conversation_id else None,
            "payload": payload,
        }
        event_str = json.dumps(event_data)

        # 3. Publish to Redis Pub-Sub
        r = await self.get_redis()
        await r.publish(REDIS_CHANNEL, event_str)

        return new_event.id

    async def get_events_since(
        self,
        last_seen_id: int,
        db: AsyncSession,
        *,
        device_id: Optional[uuid.UUID] = None,
        conversation_id: Optional[uuid.UUID] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch replay events visible to one authenticated device.

        System-global events remain visible. Conversation-global events require
        the matching selected conversation. Device-targeted events are never
        replayed to a different paired device.
        """
        stmt = select(Event).where(Event.id > last_seen_id).order_by(Event.id.asc())
        if device_id is not None:
            visibility = [
                Event.device_id == device_id,
                and_(Event.device_id.is_(None), Event.conversation_id.is_(None)),
            ]
            if conversation_id is not None:
                visibility.append(
                    and_(
                        Event.device_id.is_(None),
                        Event.conversation_id == conversation_id,
                    )
                )
            stmt = stmt.where(or_(*visibility))
        res = await db.execute(stmt)
        events = res.scalars().all()
        
        return [
            {
                "id": e.id,
                "timestamp": e.timestamp.isoformat(),
                "event_type": e.event_type,
                "device_id": str(e.device_id) if e.device_id else None,
                "conversation_id": str(e.conversation_id) if e.conversation_id else None,
                "payload": e.payload,
            }
            for e in events
        ]

    async def subscribe(self) -> aioredis.client.PubSub:
        """Create a Redis Pub-Sub subscription for listening to incoming events."""
        r = await self.get_redis()
        pubsub = r.pubsub()
        await pubsub.subscribe(REDIS_CHANNEL)
        return pubsub

    async def close(self):
        """Close Redis connection."""
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None


# Global EventBus instance
event_bus = EventBus()
