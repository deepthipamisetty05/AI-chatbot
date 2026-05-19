import redis.asyncio as aioredis
from app.config.settings import get_settings

settings = get_settings()
redis_client: aioredis.Redis = None


async def get_redis() -> aioredis.Redis:
    return redis_client


async def init_redis():
    global redis_client
    redis_client = aioredis.Redis(
        host=settings.redis_host,
        port=settings.redis_port,
        decode_responses=True,
    )


async def close_redis():
    if redis_client:
        await redis_client.close()
