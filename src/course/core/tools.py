"""Tools the Northwind agents can use (created in Session 2, extended later)."""
from __future__ import annotations

from langchain.tools import tool

from course.core.store_data import ORDERS, load_products


@tool
def get_order_status(order_id: str) -> str:
    """Look up an order by its ID (format NW-1234) and return its status and details."""
    order = ORDERS.get(order_id.strip().upper())
    if order is None:
        return f"No order found with ID {order_id}. Ask the customer to double-check it."
    details = {k: v for k, v in order.items() if k != "email"}  # never leak emails to the model
    return f"Order {order_id.upper()}: {details}"


@tool
def search_products(query: str, max_price_usd: float | None = None) -> str:
    """Search the product catalogue by keyword (name, category or description).

    Args:
        query: words to look for, e.g. "tent" or "waterproof boot".
        max_price_usd: optional upper price limit in US dollars.
    """
    words = query.lower().split()
    hits = []
    for p in load_products():
        text = f"{p['name']} {p['category']} {p['description']}".lower()
        if any(w in text for w in words) and (max_price_usd is None or p["price_usd"] <= max_price_usd):
            hits.append(f"{p['sku']} | {p['name']} | ${p['price_usd']:.2f} | {p['weight_kg']} kg | {p['description']}")
    return "\n".join(hits) if hits else "No matching products."


@tool
def calculate_shipping(order_total_usd: float, option: str = "standard", trail_club_member: bool = False) -> str:
    """Calculate the shipping price for an order.

    Args:
        order_total_usd: order value after discounts, in US dollars.
        option: one of "standard", "express" or "overnight".
        trail_club_member: True if the customer is a Trail Club member.
    """
    prices = {"standard": 6.95, "express": 14.95, "overnight": 29.95}
    option = option.lower()
    if option not in prices:
        return f"Unknown option '{option}'. Choose standard, express or overnight."
    if option == "standard" and order_total_usd > 75:
        return "Standard shipping is free (order over $75)."
    if option == "express" and trail_club_member:
        return "Express shipping is free for Trail Club members."
    return f"{option.title()} shipping costs ${prices[option]:.2f}."


SUPPORT_TOOLS = [get_order_status, search_products, calculate_shipping]
