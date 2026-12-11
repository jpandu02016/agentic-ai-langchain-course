"""A tiny fake 'database' of orders and products for the Northwind examples.

In a real system these would be SQL queries or REST calls. Keeping them as
plain Python lets every student run the examples without any setup.
"""
from __future__ import annotations

import csv
from functools import lru_cache

from course.core.config import DATA_DIR

ORDERS: dict[str, dict] = {
    "NW-1001": {"customer": "Priya Shah", "email": "priya@example.com", "status": "delivered",
                "items": ["BP-100"], "total_usd": 189.00, "delivered_on": "2026-09-10", "trail_club": True},
    "NW-1002": {"customer": "Tom Becker", "email": "tom@example.com", "status": "shipped",
                "items": ["TN-300", "EL-700"], "total_usd": 398.00, "tracking": "1Z999AA10123456784",
                "trail_club": False},
    "NW-1003": {"customer": "Ana Lopez", "email": "ana@example.com", "status": "processing",
                "items": ["FW-600"], "total_usd": 139.00, "trail_club": False},
}


@lru_cache
def load_products() -> list[dict]:
    """Read data/northwind/products.csv into a list of dicts."""
    with open(DATA_DIR / "northwind" / "products.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["price_usd"] = float(row["price_usd"])
        row["weight_kg"] = float(row["weight_kg"])
    return rows
