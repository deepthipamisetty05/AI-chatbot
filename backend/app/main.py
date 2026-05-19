"""
AI-Powered Customer Support Chatbot
Stack: Python · FastAPI · TensorFlow · OpenAI · Pinecone · PostgreSQL · Redis · AWS
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config.settings import get_settings
from app.config.database import init_db
from app.config.redis_client import init_redis, close_redis
from app.config.pinecone_client import init_pinecone
from app.ml.tf_classifier import init_classifier
from app.routers.chat import router

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: initialise all services in order."""
    print("🚀 Starting AI Chatbot...")

    # 1. PostgreSQL — create tables
    await init_db()
    print("✅ PostgreSQL ready")

    # 2. Redis — connect
    await init_redis()
    print("✅ Redis ready")

    # 3. TensorFlow — load or train classifier
    await init_classifier()
    print("✅ TensorFlow classifier ready")

    # 4. Pinecone — connect and ensure index exists
    await init_pinecone()
    print("✅ Pinecone ready")

    print("🤖 AI Chatbot fully initialised — all services online\n")
    yield

    # Shutdown
    await close_redis()
    print("👋 Shutdown complete")


app = FastAPI(
    title="AI-Powered Customer Support Chatbot",
    description=(
        "Hybrid AI pipeline: TensorFlow classifies tickets → "
        "Pinecone finds similar past issues → OpenAI generates responses"
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins.split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/")
async def root():
    return {
        "app": "AI Customer Support Chatbot",
        "version": "2.0.0",
        "stack": ["Python", "FastAPI", "TensorFlow", "OpenAI", "Pinecone", "PostgreSQL", "Redis", "AWS"],
        "docs": "/docs",
    }
