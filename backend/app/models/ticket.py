import enum
from datetime import datetime
from sqlalchemy import Column, Integer, String, Text, Enum, DateTime, BigInteger, Float
from app.config.database import Base


class TicketCategory(str, enum.Enum):
    BILLING = "BILLING"
    TECHNICAL = "TECHNICAL"
    ACCOUNT = "ACCOUNT"
    SHIPPING = "SHIPPING"
    RETURNS = "RETURNS"
    GENERAL = "GENERAL"


class TicketPriority(str, enum.Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class TicketStatus(str, enum.Enum):
    OPEN = "OPEN"
    IN_PROGRESS = "IN_PROGRESS"
    RESOLVED = "RESOLVED"
    CLOSED = "CLOSED"


class MessageRole(str, enum.Enum):
    USER = "USER"
    ASSISTANT = "ASSISTANT"


class Ticket(Base):
    __tablename__ = "tickets"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_message = Column(String(2000), nullable=False)
    ai_response = Column(Text)

    # TensorFlow classification result
    tf_category = Column(Enum(TicketCategory), default=TicketCategory.GENERAL)
    tf_confidence = Column(Float, default=0.0)      # confidence score 0.0–1.0

    # OpenAI refined category (may differ from TF if confidence is low)
    final_category = Column(Enum(TicketCategory), default=TicketCategory.GENERAL)
    priority = Column(Enum(TicketPriority), default=TicketPriority.LOW)
    status = Column(Enum(TicketStatus), default=TicketStatus.OPEN)

    assigned_to = Column(String(255))
    user_email = Column(String(255))

    # Pinecone similarity search result
    similar_ticket_id = Column(Integer, nullable=True)  # closest past ticket
    similarity_score = Column(Float, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow)
    resolved_at = Column(DateTime, nullable=True)
    resolution_time_ms = Column(BigInteger, nullable=True)
    pinecone_vector_id = Column(String(100), nullable=True)  # ID stored in Pinecone


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(36), nullable=False, index=True)
    role = Column(Enum(MessageRole), nullable=False)
    content = Column(Text, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)
    ticket_id = Column(Integer, nullable=True)
