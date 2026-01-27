"""
API Key Authentication for TicketAI API

Simple header-based API key validation.
Keys are loaded from the API_KEYS environment variable (comma-separated).
Set AUTH_DISABLED=true to bypass authentication (for local dev/testing).
"""

import os
import logging

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

logger = logging.getLogger(__name__)

# Default demo key for local development
DEFAULT_DEMO_KEY = "ticketai-dev-key-2025"

# Header scheme
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _load_api_keys() -> set[str]:
    """Load valid API keys from environment."""
    raw = os.getenv("API_KEYS", "")
    keys = {k.strip() for k in raw.split(",") if k.strip()}
    if not keys:
        keys = {DEFAULT_DEMO_KEY}
        logger.info("No API_KEYS configured — using default demo key")
    return keys


def _is_auth_disabled() -> bool:
    return os.getenv("AUTH_DISABLED", "").lower() == "true"


async def verify_api_key(
    api_key: str | None = Security(api_key_header),
) -> str | None:
    """
    FastAPI dependency that validates the X-API-Key header.

    Returns the validated key on success.
    Raises 401 if the key is missing or invalid.
    Skips validation entirely when AUTH_DISABLED=true.
    """
    if _is_auth_disabled():
        return None

    if api_key is None:
        raise HTTPException(
            status_code=401,
            detail="Missing API key. Provide it via the X-API-Key header.",
        )

    valid_keys = _load_api_keys()
    if api_key not in valid_keys:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key.",
        )

    return api_key
