"""
Ticket service — orchestrates the full AI pipeline:

  1. Get session history from Redis
  2. TensorFlow classifies the message → category + confidence
  3. Pinecone finds similar past tickets → context for OpenAI
  4. OpenAI generates a response using TF + Pinecone context
  5. Save ticket to PostgreSQL
  6. Store ticket vector in Pinecone for future similarity search
  7. Save chat messages to PostgreSQL
  8. Return full response to the user
"""

import time
import uuid
from datetime import datetime
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, desc
from redis.asyncio import Redis

from app.models.ticket import Ticket, ChatMessage, TicketCategory, TicketStatus, MessageRole
from app.schemas.schemas import ChatRequest, ChatResponse, TicketResponse, ChatMessageResponse
from app.services import openai_service, session_service
from app.services.pinecone_service import find_similar_ticket, get_similar_context, store_ticket_vector
from app.ml.tf_classifier import classify_ticket
import logging

logger = logging.getLogger(__name__)


async def process_message(
    request: ChatRequest,
    db: AsyncSession,
    redis: Redis,
) -> ChatResponse:
    start_ms = int(time.time() * 1000)
    session_id = request.session_id or str(uuid.uuid4())

    # ── Step 1: Redis — load conversation history ─────────────────────────
    history = await session_service.get_session_history(redis, session_id)
    history.append({"role": "user", "content": request.message})

    # ── Step 2: TensorFlow — classify the message ─────────────────────────
    tf_cat_str, tf_confidence = classify_ticket(request.message)
    tf_category = TicketCategory(tf_cat_str)
    logger.info(f"TF: {tf_category} ({tf_confidence:.2%})")

    # ── Step 3: Pinecone — find similar past tickets ──────────────────────
    similar_ticket_id, similarity_score = await find_similar_ticket(request.message)
    similar_context = await get_similar_context(request.message)

    # ── Step 4: OpenAI — generate response with full context ──────────────
    raw_response = await openai_service.generate_response(
        conversation_history=history,
        tf_category=tf_cat_str,
        tf_confidence=tf_confidence,
        similar_context=similar_context,
    )
    clean_reply = openai_service.clean_response(raw_response)

    # OpenAI may refine the category if TF confidence is low
    final_category = openai_service.extract_category(raw_response)
    priority = openai_service.extract_priority(raw_response)
    assigned_to = openai_service.get_assigned_team(final_category)

    # ── Step 5: PostgreSQL — persist ticket ───────────────────────────────
    ticket = Ticket(
        user_message=request.message,
        ai_response=clean_reply,
        tf_category=tf_category,
        tf_confidence=tf_confidence,
        final_category=final_category,
        priority=priority,
        status=TicketStatus.OPEN,
        assigned_to=assigned_to,
        user_email=request.user_email or "",
        similar_ticket_id=similar_ticket_id,
        similarity_score=similarity_score,
        resolution_time_ms=int(time.time() * 1000) - start_ms,
    )
    db.add(ticket)
    await db.flush()
    await db.refresh(ticket)

    # ── Step 6: Pinecone — store vector for future searches ───────────────
    vector_id = await store_ticket_vector(
        ticket_id=ticket.id,
        message=request.message,
        category=final_category.value,
        priority=priority.value,
    )
    ticket.pinecone_vector_id = vector_id

    # ── Step 7: PostgreSQL — persist chat messages ────────────────────────
    history.append({"role": "assistant", "content": clean_reply})
    await session_service.save_session_history(redis, session_id, history)

    db.add(ChatMessage(session_id=session_id, role=MessageRole.USER,
                       content=request.message, ticket_id=ticket.id))
    db.add(ChatMessage(session_id=session_id, role=MessageRole.ASSISTANT,
                       content=clean_reply, ticket_id=ticket.id))

    logger.info(f"Ticket #{ticket.id} → TF:{tf_category}({tf_confidence:.0%}) "
                f"→ Final:{final_category} / {priority} → {assigned_to}")

    return ChatResponse(
        reply=clean_reply,
        session_id=session_id,
        ticket_id=ticket.id,
        tf_category=tf_category,
        tf_confidence=round(tf_confidence, 3),
        final_category=final_category,
        priority=priority,
        assigned_to=assigned_to,
        status=TicketStatus.OPEN,
        similar_ticket_id=similar_ticket_id,
        similarity_score=round(similarity_score, 3) if similarity_score else None,
    )


async def get_all_tickets(db: AsyncSession, limit: int = 100) -> list[TicketResponse]:
    result = await db.execute(select(Ticket).order_by(desc(Ticket.created_at)).limit(limit))
    return [TicketResponse.model_validate(t) for t in result.scalars().all()]


async def get_ticket_by_id(db: AsyncSession, ticket_id: int) -> Ticket | None:
    result = await db.execute(select(Ticket).where(Ticket.id == ticket_id))
    return result.scalar_one_or_none()


async def update_ticket_status(
    db: AsyncSession, ticket_id: int, new_status: TicketStatus
) -> Ticket | None:
    ticket = await get_ticket_by_id(db, ticket_id)
    if not ticket:
        return None
    ticket.status = new_status
    if new_status == TicketStatus.RESOLVED:
        ticket.resolved_at = datetime.utcnow()
    return ticket


async def get_session_messages(
    db: AsyncSession, session_id: str
) -> list[ChatMessageResponse]:
    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.timestamp)
    )
    return [ChatMessageResponse.model_validate(m) for m in result.scalars().all()]
