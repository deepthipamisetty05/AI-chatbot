from pinecone import Pinecone, ServerlessSpec
from app.config.settings import get_settings
import logging

logger = logging.getLogger(__name__)
settings = get_settings()

pc: Pinecone = None
index = None


async def init_pinecone():
    """Initialize Pinecone client and ensure index exists."""
    global pc, index
    pc = Pinecone(api_key=settings.pinecone_api_key)

    # Create index if it doesn't exist
    existing = [i.name for i in pc.list_indexes()]
    if settings.pinecone_index_name not in existing:
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=384,      # matches our TF embedding size
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        logger.info(f"Pinecone index '{settings.pinecone_index_name}' created")

    index = pc.Index(settings.pinecone_index_name)
    logger.info("Pinecone initialized")


def get_index():
    return index
