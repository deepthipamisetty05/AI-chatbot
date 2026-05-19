"""
OpenAI response generation service.

OpenAI handles the natural language response.
TensorFlow handles the initial classification.
Pinecone provides similar past ticket context.

The system prompt is enriched with:
  1. TensorFlow's classification result (with confidence)
  2. Similar past tickets from Pinecone (if found)
This means OpenAI generates a more targeted, context-aware reply.
"""

import json
import logging
from openai import AsyncOpenAI
from app.config.settings import get_settings
from app.models.ticket import TicketCategory, TicketPriority

logger = logging.getLogger(__name__)
settings = get_settings()
client = AsyncOpenAI(api_key=settings.openai_api_key)

ROUTING_MAP = {
    TicketCategory.BILLING:   "billing-team@support.com",
    TicketCategory.TECHNICAL: "tech-team@support.com",
    TicketCategory.ACCOUNT:   "account-team@support.com",
    TicketCategory.SHIPPING:  "shipping-team@support.com",
    TicketCategory.RETURNS:   "returns-team@support.com",
    TicketCategory.GENERAL:   "general-team@support.com",
}


def build_system_prompt(
    tf_category: str,
    tf_confidence: float,
    similar_context: str,
) -> str:
    """
    Build a dynamic system prompt that includes TF classification
    and Pinecone similar ticket context.
    """
    confidence_note = (
        f"Our classifier pre-identified this as a {tf_category} issue "
        f"with {tf_confidence:.0%} confidence."
        if tf_confidence >= 0.70
        else "The issue category is uncertain — use your judgment."
    )

    similar_section = (
        f"\n\nSimilar past tickets for context:\n{similar_context}"
        if similar_context
        else ""
    )

    return f"""You are a helpful customer support assistant. {confidence_note}
{similar_section}

Your job:
1. Provide a helpful, empathetic response to the customer
2. At the END of your response, always include this JSON block:
{{"category": "<CATEGORY>", "priority": "<PRIORITY>"}}

Categories: BILLING | TECHNICAL | ACCOUNT | SHIPPING | RETURNS | GENERAL
Priorities:
- CRITICAL: service down, data loss, security breach
- HIGH: core features broken, unable to complete tasks
- MEDIUM: degraded experience, workaround exists
- LOW: general questions, minor issues

Be professional and actionable. Keep the response concise."""


async def generate_response(
    conversation_history: list[dict],
    tf_category: str,
    tf_confidence: float,
    similar_context: str,
) -> str:
    """Call OpenAI with enriched prompt and conversation history."""
    try:
        system_prompt = build_system_prompt(tf_category, tf_confidence, similar_context)
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(conversation_history)

        response = await client.chat.completions.create(
            model=settings.openai_model,
            messages=messages,
            max_tokens=settings.openai_max_tokens,
            temperature=0.7,
        )
        return response.choices[0].message.content

    except Exception as e:
        logger.error(f"OpenAI API error: {e}")
        return f'I apologize, I\'m having trouble right now. Please try again shortly. {{"category": "{tf_category}", "priority": "HIGH"}}'


def extract_category(ai_response: str) -> TicketCategory:
    try:
        data = json.loads(_extract_json(ai_response))
        return TicketCategory(data.get("category", "GENERAL"))
    except Exception:
        return TicketCategory.GENERAL


def extract_priority(ai_response: str) -> TicketPriority:
    try:
        data = json.loads(_extract_json(ai_response))
        return TicketPriority(data.get("priority", "LOW"))
    except Exception:
        return TicketPriority.LOW


def clean_response(ai_response: str) -> str:
    idx = ai_response.rfind("{")
    return ai_response[:idx].strip() if idx > 0 else ai_response.strip()


def get_assigned_team(category: TicketCategory) -> str:
    return ROUTING_MAP.get(category, "general-team@support.com")


def _extract_json(text: str) -> str:
    s, e = text.rfind("{"), text.rfind("}")
    return text[s:e + 1] if s >= 0 and e > s else "{}"
