from pydantic import BaseModel
from typing import Optional
from datetime import datetime
from app.models.ticket import TicketCategory, TicketPriority, TicketStatus, MessageRole


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    user_email: Optional[str] = ""


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    ticket_id: int
    tf_category: TicketCategory
    tf_confidence: float
    final_category: TicketCategory
    priority: TicketPriority
    assigned_to: str
    status: TicketStatus
    similar_ticket_id: Optional[int] = None
    similarity_score: Optional[float] = None


class TicketResponse(BaseModel):
    id: int
    user_message: str
    ai_response: Optional[str]
    tf_category: TicketCategory
    tf_confidence: float
    final_category: TicketCategory
    priority: TicketPriority
    status: TicketStatus
    assigned_to: Optional[str]
    user_email: Optional[str]
    similar_ticket_id: Optional[int]
    similarity_score: Optional[float]
    created_at: datetime
    resolved_at: Optional[datetime]
    resolution_time_ms: Optional[int]

    class Config:
        from_attributes = True


class TicketStatusUpdate(BaseModel):
    status: TicketStatus


class ChatMessageResponse(BaseModel):
    id: int
    session_id: str
    role: MessageRole
    content: str
    timestamp: datetime
    ticket_id: Optional[int]

    class Config:
        from_attributes = True
