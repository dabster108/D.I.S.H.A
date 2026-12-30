"""Clerk token verification, profile ownership, and signed-out access."""

import asyncio
import time
import uuid
from types import SimpleNamespace

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api import auth
from app.api.deps import get_db
from app.api.routes import profile as profile_routes
from app.db.models import InterviewSession, StudentProfile, User
from app.main import app
from app.services.skill_gap import load_gap_context

ISSUER = "https://test.clerk.accounts.dev"
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
PUBLIC = {
    ("get", "/health"),
    ("get", "/health/db"),
    ("get", "/api/skills"),
    ("get", "/api/skills/by-role"),
    ("get", "/api/jobs/status"),
}


@compiles(JSONB, "sqlite")
def _jsonb_as_json(element, compiler, **kw):
    return "JSON"


class AsyncShim:
    """Just enough of AsyncSession, over an in-memory SQLite session."""

    def __init__(self, session):
        self.s = session

    def add(self, obj):
        self.s.add(obj)

    def __getattr__(self, name):
        async def call(*args, **kwargs):
            return getattr(self.s, name)(*args, **kwargs)

        return call


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    User.metadata.create_all(engine)
    with Session(engine, expire_on_commit=False) as session:
        yield session


@pytest.fixture
def client(db, monkeypatch):
    settings = SimpleNamespace(clerk_issuer=ISSUER, clerk_secret_key=None, admin_api_key="admin-key")
    monkeypatch.setattr(auth, "get_settings", lambda: settings)
    signing_key = SimpleNamespace(key=KEY.public_key())
    monkeypatch.setattr(
        auth, "_jwks_client", lambda _: SimpleNamespace(get_signing_key_from_jwt=lambda _t: signing_key)
    )
    app.dependency_overrides[get_db] = lambda: AsyncShim(db)
    yield TestClient(app)  # no lifespan: skips the embedding warm-up
    app.dependency_overrides.clear()


def token(sub="alice", *, key=KEY, **claims):
    now = int(time.time())
    return jwt.encode({"sub": sub, "iss": ISSUER, "exp": now + 60, **claims}, key, algorithm="RS256")


def headers(sub="alice", **kw):
    return {"Authorization": f"Bearer {token(sub, **kw)}"}


def make_profile(db, clerk_id=None, email=None, *, with_user=True):
    user = None
    if with_user:
        user = User(clerk_user_id=clerk_id, email=email or f"{clerk_id}@example.com")
        db.add(user)
        db.flush()
    profile = StudentProfile(
        user_id=user.id if user else None, email=email, skills=["Python"], target_role="Backend Developer"
    )
    db.add(profile)
    db.commit()
    return profile


def test_every_private_endpoint_rejects_signed_out_callers(client):
    checked = 0
    for path, methods in app.openapi()["paths"].items():
        url = path.replace("{clerk_user_id}", "alice")
        while "{" in url:
            url = url[: url.index("{")] + str(uuid.uuid4()) + url[url.index("}") + 1 :]
        for method in methods:
            if (method, path) in PUBLIC or path.startswith("/api/admin"):
                continue
            assert client.request(method, url).status_code == 401, f"{method} {path}"
            checked += 1
    assert checked > 20


@pytest.mark.parametrize(
    "bad",
    [
        {"key": OTHER_KEY},
        {"exp": int(time.time()) - 3600},
        {"iss": "https://evil.example.com"},
    ],
)
def test_bad_tokens_rejected(client, db, bad):
    profile = make_profile(db, "alice")
    assert client.get(f"/api/profile/{profile.id}", headers=headers(**bad)).status_code == 401


def test_unsigned_token_rejected(client, db):
    profile = make_profile(db, "alice")
    forged = jwt.encode({"sub": "alice", "iss": ISSUER, "exp": int(time.time()) + 60}, None, algorithm="none")
    response = client.get(f"/api/profile/{profile.id}", headers={"Authorization": f"Bearer {forged}"})
    assert response.status_code == 401


def test_missing_issuer_fails_closed(client, monkeypatch):
    monkeypatch.setattr(auth, "get_settings", lambda: SimpleNamespace(clerk_issuer=None, admin_api_key=None))
    assert client.get(f"/api/profile/{uuid.uuid4()}", headers=headers()).status_code == 503


def test_student_sees_only_their_own_profile(client, db):
    mine, theirs = make_profile(db, "alice"), make_profile(db, "bob")
    assert client.get(f"/api/profile/{mine.id}", headers=headers()).status_code == 200
    for method, url, body in [
        ("get", f"/api/profile/{theirs.id}", None),
        ("patch", f"/api/profile/{theirs.id}", {"location": "x"}),
        ("get", f"/api/gap/{theirs.id}", None),
        ("get", f"/api/gap/{theirs.id}/history", None),
        ("get", f"/api/dashboard/{theirs.id}", None),
        ("get", f"/api/roadmap/{theirs.id}", None),
        ("get", f"/api/learning/{theirs.id}", None),
        ("get", f"/api/interview/{theirs.id}/history", None),
        ("get", f"/api/practice/history/{theirs.id}", None),
        ("get", f"/api/jobs/match/{theirs.id}", None),
        ("post", "/api/gap", {"profile_id": str(theirs.id)}),
        ("post", "/api/gap/market", {"profile_id": str(theirs.id)}),
        ("post", "/api/interview/start", {"profile_id": str(theirs.id)}),
    ]:
        response = client.request(method, url, json=body, headers=headers())
        assert (response.status_code, response.json()["detail"]) == (404, "Profile not found"), url


def test_cannot_answer_someone_elses_interview(client, db):
    theirs = make_profile(db, "bob")
    session = InterviewSession(
        profile_id=theirs.id, target_role="Backend Developer", track="technical", difficulty="easy"
    )
    db.add(session)
    db.commit()
    response = client.post(
        "/api/interview/answer", json={"session_id": str(session.id), "answer": "hi"}, headers=headers()
    )
    assert response.status_code == 404


def test_gap_ignores_another_profiles_session(db):
    mine, theirs = make_profile(db, "alice"), make_profile(db, "bob")
    session = InterviewSession(
        profile_id=theirs.id, target_role="Backend Developer", track="technical", difficulty="easy"
    )
    db.add(session)
    db.commit()
    ctx = asyncio.run(load_gap_context(AsyncShim(db), mine.id, interview_session_id=session.id))
    assert ctx.interview is None


def test_by_clerk_rejects_other_accounts(client, db):
    make_profile(db, "bob")
    assert client.get("/api/profile/by-clerk/bob", headers=headers()).status_code == 403


def test_typed_email_cannot_claim_a_profile(client, db):
    make_profile(db, email="victim@example.com", with_user=False)
    url = "/api/profile/by-clerk/alice?email=victim@example.com"
    assert client.get(url, headers=headers()).status_code == 404


@pytest.mark.parametrize("with_user", [True, False])
def test_verified_email_claims_an_unowned_profile(client, db, monkeypatch, with_user):
    legacy = make_profile(db, email="alice@example.com", with_user=with_user)
    monkeypatch.setattr(profile_routes, "fetch_verified_email", _returns("Alice@example.com"))
    response = client.get("/api/profile/by-clerk/alice", headers=headers())
    assert response.status_code == 200
    assert response.json()["id"] == str(legacy.id)


def test_verified_email_cannot_take_an_owned_profile(client, db, monkeypatch):
    make_profile(db, "bob", email="shared@example.com")
    monkeypatch.setattr(profile_routes, "fetch_verified_email", _returns("shared@example.com"))
    assert client.get("/api/profile/by-clerk/alice", headers=headers()).status_code == 404


def test_create_profile_uses_token_identity(client, db):
    body = {"skills": ["Python"], "target_role": "Backend Developer", "email": "alice@example.com"}
    assert client.post("/api/profile", json={**body, "clerk_user_id": "bob"}, headers=headers()).status_code == 403
    created = client.post("/api/profile", json=body, headers=headers())
    assert created.status_code == 201
    assert client.get(f"/api/profile/{created.json()['id']}", headers=headers()).status_code == 200
    assert client.post("/api/profile", json=body, headers=headers()).status_code == 409


def test_leaderboard_accepts_admin_key(client):
    assert client.get("/api/leaderboard", headers={"X-Admin-Key": "wrong"}).status_code == 401
    assert client.get("/api/leaderboard", headers={"X-Admin-Key": "admin-key"}).status_code == 200


def _returns(value):
    async def fake(_clerk_user_id):
        return value

    return fake
