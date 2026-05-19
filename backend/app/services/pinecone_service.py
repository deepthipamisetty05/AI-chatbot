"""
Pinecone vector search service.

Every resolved ticket is stored in Pinecone as a vector embedding.
When a new ticket arrives, we search Pinecone for the most similar
past ticket. If the similarity is high enough, we can:
  1. Surface the past resolution to the agent
  2. Use it as context for the OpenAI response
  3. Pre-fill the category/priority based on the similar ticket
"""

import uuid
import logging
from app.config.pinecone_client import get_index
from app.ml.tf_classifier import get_text_embedding

logger = logging.getLogger(__name__)

SIMILARITY_THRESHOLD = 0.82   # above this score → high-confidence match


async def store_ticket_vector(
    ticket_id: int,
    message: str,
    category: str,
    priority: str,
) -> str:
    """
    Generate embedding for a ticket message and store in Pinecone.
    Returns the Pinecone vector ID.
    """
    index = get_index()
    if index is None:
        logger.warning("Pinecone index not available — skipping vector store")
        return ""

    vector_id = f"ticket-{ticket_id}-{uuid.uuid4().hex[:8]}"
    embedding = get_text_embedding(message)

    index.upsert(vectors=[{
        "id": vector_id,
        "values": embedding,
        "metadata": {
            "ticket_id": ticket_id,
            "category": category,
            "priority": priority,
            "message_preview": message[:200],
        }
    }])

    logger.info(f"Stored vector {vector_id} in Pinecone for ticket {ticket_id}")
    return vector_id


async def find_similar_ticket(
    message: str,
    top_k: int = 3,
) -> tuple[int | None, float | None]:
    """
    Search Pinecone for the most similar past ticket.
    Returns (ticket_id, similarity_score) of the top match,
    or (None, None) if no strong match found.
    """
    index = get_index()
    if index is None:
        return None, None

    embedding = get_text_embedding(message)

    try:
        results = index.query(
            vector=embedding,
            top_k=top_k,
            include_metadata=True,
        )

        if not results.matches:
            return None, None

        top = results.matches[0]
        score = float(top.score)

        if score >= SIMILARITY_THRESHOLD:
            ticket_id = int(top.metadata.get("ticket_id", 0))
            logger.info(f"Pinecone: similar ticket #{ticket_id} found (score={score:.3f})")
            return ticket_id, score
        else:
            logger.info(f"Pinecone: best match score {score:.3f} below threshold {SIMILARITY_THRESHOLD}")
            return None, None

    except Exception as e:
        logger.error(f"Pinecone query error: {e}")
        return None, None


async def get_similar_context(message: str) -> str:
    """
    Return a context string describing similar past tickets.
    Used to enrich the OpenAI prompt.
    """
    index = get_index()
    if index is None:
        return ""

    embedding = get_text_embedding(message)

    try:
        results = index.query(
            vector=embedding,
            top_k=2,
            include_metadata=True,
        )

        if not results.matches:
            return ""

        context_parts = []
        for match in results.matches:
            if float(match.score) >= 0.70:
                meta = match.metadata
                context_parts.append(
                    f"- Similar past issue ({meta.get('category', 'GENERAL')}, "
                    f"score {match.score:.0%}): {meta.get('message_preview', '')[:100]}"
                )

        return "\n".join(context_parts) if context_parts else ""

    except Exception as e:
        logger.error(f"Pinecone context error: {e}")
        return ""
