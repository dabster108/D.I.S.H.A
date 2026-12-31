"""Clerk session verification and profile ownership checks.

The browser sends its Clerk session token as `Authorization: Bearer <jwt>`.
Identity always comes from the verified token — never from ids or emails in
the request, which a caller can set to anything.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import uuid
from functools import lru_cache

import httpx
import jwt
from fastapi import Depends, Header, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import StudentProfile, User

logger = logging.getLogger("disha.auth")

CLERK_API_URL = "https://api.clerk.com/v1"

_bearer = HTTPBearer(auto_error=False)


@lru_cache
def _jwks_client(issuer: str) -> jwt.PyJWKClient:
    return jwt.PyJWKClient(f"{issuer}/.well-known/jwks.json", cache_keys=True, timeout=10)


def _verify_token(token: str, issuer: str) -> str:
    """Return the Clerk user id for a valid session token. Blocking (JWKS fetch)."""
    key = _jwks_client(issuer).get_signing_key_from_jwt(token).key
    claims = jwt.decode(
        token,
        key,
        algorithms=["RS256"],
        issuer=issuer,
        leeway=10,
        options={"require": ["exp", "iss", "sub"], "verify_aud": False},
    )
    return claims["sub"]


async def get_current_user_id(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> str:
    """Clerk user id of the caller. 401 when not signed in."""
    issuer = (get_settings().clerk_issuer or "").rstrip("/")
    if not issuer:
        raise HTTPException(status_code=503, detail="CLERK_ISSUER is not configured")
    if credentials is None:
        raise HTTPException(status_code=401, detail="Sign in required")
    try:
        return await asyncio.to_thread(_verify_token, credentials.credentials, issuer)
    except jwt.PyJWKClientConnectionError:
        logger.warning("Could not fetch Clerk signing keys", exc_info=True)
        raise HTTPException(status_code=503, detail="Sign-in service unavailable") from None
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired session") from None


def is_admin_key(key: str | None) -> bool:
    expected = get_settings().admin_api_key
    return bool(expected and key) and secrets.compare_digest(key.encode(), expected.encode())


async def require_user_or_admin(
    x_admin_key: str | None = Header(default=None),
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> None:
    if not is_admin_key(x_admin_key):
        await get_current_user_id(credentials)


async def get_owned_profile(db: AsyncSession, profile_id: uuid.UUID, clerk_user_id: str) -> StudentProfile:
    """Load a profile only if it belongs to the caller.

    404 rather than 403 for someone else's profile, so ids can't be probed.
    """
    result = await db.execute(
        select(StudentProfile)
        .join(User, StudentProfile.user_id == User.id)
        .where(StudentProfile.id == profile_id, User.clerk_user_id == clerk_user_id)
    )
    profile = result.scalar_one_or_none()
    if profile is None:
        raise HTTPException(status_code=404, detail="Profile not found")
    return profile


async def fetch_verified_email(clerk_user_id: str) -> str | None:
    """The account's Clerk-verified email, or None if it can't be confirmed."""
    secret = get_settings().clerk_secret_key
    if not secret:
        return None
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(
                f"{CLERK_API_URL}/users/{clerk_user_id}",
                headers={"Authorization": f"Bearer {secret}"},
            )
            response.raise_for_status()
            user = response.json()
    except (httpx.HTTPError, ValueError):
        logger.warning("Clerk user lookup failed", exc_info=True)
        return None

    verified = {
        entry["id"]: entry["email_address"]
        for entry in user.get("email_addresses") or []
        if (entry.get("verification") or {}).get("status") == "verified"
    }
    primary = verified.get(user.get("primary_email_address_id"))
    return primary or next(iter(verified.values()), None)
