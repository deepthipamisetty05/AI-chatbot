import uuid
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from redis.asyncio import Redis

from app.config.database import get_db
from app.config.redis_client import get_redis
from app.schemas.schemas import (
    ChatRequest, ChatResponse, TicketResponse,
    TicketStatusUpdate, ChatMessageResponse
)
from app.services import ticket_service
from app.models.ticket import TicketStatus

router = APIRouter(prefix="/api")


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    db: AsyncSession = Depends(get_db),
    redis: Redis = Depends(get_redis),
):
    """
    Main chat endpoint.
    Pipeline: Redis → TensorFlow → Pinecone → OpenAI → PostgreSQL → Pinecone
    """
    if not request.session_id:
        request.session_id = str(uuid.uuid4())
    return await ticket_service.process_message(request, db, redis)


@router.get("/tickets", response_model=list[TicketResponse])
async def get_tickets(
    limit: int = 100,
    db: AsyncSession = Depends(get_db),
):
    """Get all tickets ordered by creation date."""
    return await ticket_service.get_all_tickets(db, limit)


@router.get("/tickets/{ticket_id}", response_model=TicketResponse)
async def get_ticket(ticket_id: int, db: AsyncSession = Depends(get_db)):
    """Get a single ticket by ID."""
    ticket = await ticket_service.get_ticket_by_id(db, ticket_id)
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return TicketResponse.model_validate(ticket)


@router.patch("/tickets/{ticket_id}/status", response_model=TicketResponse)
async def update_status(
    ticket_id: int,
    body: TicketStatusUpdate,
    db: AsyncSession = Depends(get_db),
):
    """Update ticket status (OPEN → IN_PROGRESS → RESOLVED → CLOSED)."""
    ticket = await ticket_service.update_ticket_status(db, ticket_id, body.status)
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return TicketResponse.model_validate(ticket)


@router.get("/sessions/{session_id}/messages", response_model=list[ChatMessageResponse])
async def get_session_messages(session_id: str, db: AsyncSession = Depends(get_db)):
    """Get full conversation history for a session."""
    return await ticket_service.get_session_messages(db, session_id)


@router.get("/health")
async def health():
    return {"status": "ok", "service": "AI Chatbot — Python + TensorFlow + Pinecone + OpenAI"}
