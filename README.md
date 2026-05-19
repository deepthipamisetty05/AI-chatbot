# AI-Powered Customer Support Chatbot

Hybrid AI pipeline using **Python · FastAPI · TensorFlow · OpenAI API · Pinecone · PostgreSQL · Redis · AWS**

## How the AI Pipeline Works

```
User message
     │
     ▼
┌─────────────┐
│   Redis     │  ← Load conversation history (session cache)
└─────────────┘
     │
     ▼
┌─────────────┐
│ TensorFlow  │  ← Classify ticket: BILLING / TECHNICAL / ACCOUNT ...
│  Classifier │    Returns category + confidence score (0.0–1.0)
└─────────────┘
     │
     ▼
┌─────────────┐
│  Pinecone   │  ← Vector similarity search
│Vector Search│    Finds most similar past resolved ticket
└─────────────┘
     │
     ▼
┌─────────────┐
│  OpenAI API │  ← Generate response using:
│  GPT-3.5   │    · Conversation history
│             │    · TF classification + confidence
│             │    · Pinecone similar ticket context
└─────────────┘
     │
     ▼
┌─────────────┐
│  PostgreSQL │  ← Save ticket + messages permanently
└─────────────┘
     │
     ▼
┌─────────────┐
│  Pinecone   │  ← Store new ticket vector for future searches
└─────────────┘
     │
     ▼
Response → User
```

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Backend API | Python + FastAPI | REST endpoints, async request handling |
| ML Classification | TensorFlow 2.15 | Text classification → ticket category |
| Response Generation | OpenAI GPT-3.5 | Natural language response + refinement |
| Vector Search | Pinecone | Semantic similarity of past tickets |
| Session Cache | Redis | Conversation history (30 min TTL) |
| Persistent Storage | PostgreSQL | Tickets + chat messages |
| Deployment | AWS ECS + Docker | Container orchestration |

## Quick Start

### Prerequisites
- Docker & Docker Compose
- OpenAI API key
- Pinecone API key (free tier works)

### Run
```bash
export OPENAI_API_KEY=sk-your-key-here
export PINECONE_API_KEY=your-pinecone-key
docker-compose up --build
```

Open http://localhost:3000

> On first startup, TensorFlow trains the classifier (~30 seconds).
> Subsequent starts load the saved model instantly.

### Run locally (no Docker)
```bash
# Start PostgreSQL and Redis
# Then:
cd backend
pip install -r requirements.txt
cp .env.example .env   # fill in your keys
uvicorn app.main:app --reload --port 8080

cd frontend
npm install && npm start
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/chat` | Send message — runs full AI pipeline |
| GET | `/api/tickets` | List all tickets |
| GET | `/api/tickets/{id}` | Get single ticket |
| PATCH | `/api/tickets/{id}/status` | Update ticket status |
| GET | `/api/sessions/{id}/messages` | Get session history |
| GET | `/api/health` | Health check |
| GET | `/docs` | Swagger UI (auto-generated) |

## Chat Response Fields

```json
{
  "reply": "I can help with that billing issue...",
  "session_id": "uuid",
  "ticket_id": 42,
  "tf_category": "BILLING",
  "tf_confidence": 0.94,
  "final_category": "BILLING",
  "priority": "HIGH",
  "assigned_to": "billing-team@support.com",
  "similar_ticket_id": 15,
  "similarity_score": 0.91
}
```

## Project Structure

```
backend/
├── app/
│   ├── main.py                    ← FastAPI app + startup
│   ├── config/
│   │   ├── settings.py            ← Pydantic env config
│   │   ├── database.py            ← SQLAlchemy async setup
│   │   ├── redis_client.py        ← Redis connection
│   │   └── pinecone_client.py     ← Pinecone init
│   ├── ml/
│   │   └── tf_classifier.py       ← TensorFlow model (train + predict + embed)
│   ├── models/ticket.py           ← SQLAlchemy ORM models
│   ├── schemas/schemas.py         ← Pydantic request/response schemas
│   ├── services/
│   │   ├── ticket_service.py      ← Main pipeline orchestrator
│   │   ├── openai_service.py      ← OpenAI response generation
│   │   ├── pinecone_service.py    ← Vector store + similarity search
│   │   └── session_service.py     ← Redis session management
│   └── routers/chat.py            ← FastAPI route definitions
frontend/
├── src/
│   ├── components/Chat.js         ← Chat UI with AI metadata panel
│   └── services/api.js            ← HTTP calls to backend
```
