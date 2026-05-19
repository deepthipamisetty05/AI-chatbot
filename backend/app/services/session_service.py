import json
from redis.asyncio import Redis
import logging

logger = logging.getLogger(__name__)
SESSION_TTL = 1800   # 30 minutes
MAX_HISTORY = 10


async def get_session_history(redis: Redis, session_id: str) -> list[dict]:
    try:
        data = await redis.get(f"session:{session_id}")
        return json.loads(data) if data else []
    except Exception as e:
        logger.error(f"Redis get error: {e}")
        return []


async def save_session_history(redis: Redis, session_id: str, history: list[dict]):
    try:
        trimmed = history[-MAX_HISTORY:] if len(history) > MAX_HISTORY else history
        await redis.setex(f"session:{session_id}", SESSION_TTL, json.dumps(trimmed))
    except Exception as e:
        logger.error(f"Redis set error: {e}")


async def clear_session(redis: Redis, session_id: str):
    await redis.delete(f"session:{session_id}")
