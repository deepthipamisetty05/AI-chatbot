from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/chatbot_db"
    redis_host: str = "localhost"
    redis_port: int = 6379
    openai_api_key: str = "your-key-here"
    openai_model: str = "gpt-3.5-turbo"
    openai_max_tokens: int = 500
    pinecone_api_key: str = "your-pinecone-key"
    pinecone_index_name: str = "chatbot-tickets"
    pinecone_environment: str = "gcp-starter"
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_region: str = "us-east-1"
    aws_s3_bucket: str = "chatbot-models-bucket"
    cors_origins: str = "http://localhost:3000"
    model_path: str = "app/ml/models/ticket_classifier"

    class Config:
        env_file = ".env"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
