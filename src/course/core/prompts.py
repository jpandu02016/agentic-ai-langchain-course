"""Reusable prompt templates (created in Session 1, extended later)."""
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

COMPANY = "Northwind Outdoor Gear"

SUPPORT_SYSTEM = (
    f"You are a friendly, concise customer-support assistant for {COMPANY}, "
    "an outdoor equipment retailer based in Portland, Oregon. "
    "If you do not know something, say so - never invent policies, prices or order details."
)

SUPPORT_CHAT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SUPPORT_SYSTEM),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)
