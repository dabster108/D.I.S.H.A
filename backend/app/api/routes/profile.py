from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.auth import fetch_verified_email, get_current_user_id, get_owned_profile
from app.api.deps import get_db
from app.db.models import LearningCurriculum, Roadmap, StudentProfile, User
from app.services.cv_parser import EducationEntry, ExperienceEntry, extract_text, parse_cv

router = APIRouter(prefix="/api/profile", tags=["profile"])

MAX_RESUME_BYTES = 5 * 1024 * 1024


class ProfileCreate(BaseModel):
    clerk_user_id: str | None = Field(None, min_length=1, max_length=255)
    full_name: str | None = None
    email: str | None = None
    phone: str | None = None
    summary: str | None = None
    years_of_experience: float | None = Field(None, ge=0, le=50)
    education: list[EducationEntry] = Field(default_factory=list)
    experience: list[ExperienceEntry] = Field(default_factory=list)
    skills: list[str] = Field(min_length=1, description="Skill names, e.g. ['Python', 'SQL']")
    skills_source: Literal["manual", "cv"] = "manual"
    target_role: str = Field(min_length=2, max_length=255)
    location: str | None = None
    time_per_week: int | None = Field(None, ge=1, le=100, description="Hours available per week")
    budget: str | None = Field(None, description="e.g. 'free', 'NPR 5000/month'")


class ProfileOut(ProfileCreate):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    profile_meta: dict = Field(default_factory=dict)
    settings_meta: dict = Field(default_factory=dict)
    created_at: datetime


class ProfilePatch(BaseModel):
    full_name: str | None = None
    email: str | None = None
    phone: str | None = None
    summary: str | None = None
    years_of_experience: float | None = Field(None, ge=0, le=50)
    education: list[EducationEntry] | None = None
    experience: list[ExperienceEntry] | None = None
    skills: list[str] | None = Field(None, min_length=1)
    skills_source: Literal["manual", "cv"] | None = None
    target_role: str | None = Field(None, min_length=2, max_length=255)
    location: str | None = None
    time_per_week: int | None = Field(None, ge=1, le=100)
    budget: str | None = None
    profile_meta: dict | None = None
    settings_meta: dict | None = None


def _deep_merge(base: dict, patch: dict) -> dict:
    merged = dict(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class ResumeParseResult(BaseModel):
    filename: str
    full_name: str | None
    email: str | None
    phone: str | None
    summary: str | None
    years_of_experience: float | None
    education: list[EducationEntry]
    experience: list[ExperienceEntry]
    skills: list[str]
    skills_source: Literal["cv"] = "cv"
    suggested_target_role: str | None
    extraction: str  # 'mistral-ocr' | 'pypdf' | 'docx' | combined
    parse_warnings: list[str] = Field(default_factory=list)
    note: str = "Review these fields, then save them via POST /api/profile."


async def _get_or_create_user(
    db: AsyncSession,
    *,
    clerk_user_id: str,
    email: str | None,
    full_name: str | None,
) -> User:
    result = await db.execute(select(User).where(User.clerk_user_id == clerk_user_id))
    user = result.scalar_one_or_none()
    if user is not None:
        if full_name and not user.full_name:
            user.full_name = full_name
        if email and user.email.endswith("@users.clerk.invalid"):
            user.email = email
        return user

    if email:
        result = await db.execute(select(User).where(func.lower(User.email) == email.strip().lower()))
        user = result.scalar_one_or_none()
        if user is not None:
            if user.clerk_user_id and user.clerk_user_id != clerk_user_id:
                raise HTTPException(
                    status_code=409,
                    detail="This email is already linked to a different account.",
                )
            user.clerk_user_id = clerk_user_id
            if full_name and not user.full_name:
                user.full_name = full_name
            return user

    resolved_email = email or f"{clerk_user_id}@users.clerk.invalid"
    user = User(clerk_user_id=clerk_user_id, email=resolved_email, full_name=full_name)
    db.add(user)
    await db.flush()
    return user


async def _profile_for_clerk_user(db: AsyncSession, clerk_user_id: str) -> StudentProfile | None:
    """The caller's profile, claiming an unowned legacy one by verified email if needed."""
    result = await db.execute(
        select(StudentProfile)
        .join(User, StudentProfile.user_id == User.id)
        .where(User.clerk_user_id == clerk_user_id)
        .order_by(StudentProfile.created_at.desc())
        .limit(1)
    )
    profile = result.scalar_one_or_none()
    if profile is not None:
        return profile

    # Only an email Clerk has verified may claim a profile, and only one that
    # no other Clerk account owns — a typed-in email proves nothing.
    email = await fetch_verified_email(clerk_user_id)
    if not email:
        return None
    email_norm = email.strip().lower()
    result = await db.execute(
        select(StudentProfile)
        .outerjoin(User, StudentProfile.user_id == User.id)
        .where(
            or_(func.lower(StudentProfile.email) == email_norm, func.lower(User.email) == email_norm),
            User.clerk_user_id.is_(None),
        )
        .order_by(StudentProfile.created_at.desc())
        .limit(1)
    )
    profile = result.scalar_one_or_none()
    if profile is None:
        return None

    try:
        user = await _get_or_create_user(
            db, clerk_user_id=clerk_user_id, email=email, full_name=profile.full_name
        )
    except HTTPException:
        return None
    profile.user_id = user.id
    await db.commit()
    await db.refresh(profile)
    return profile


@router.post("", response_model=ProfileOut, status_code=201)
async def create_profile(
    payload: ProfileCreate,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
) -> StudentProfile:
    if payload.clerk_user_id and payload.clerk_user_id != user_id:
        raise HTTPException(status_code=403, detail="Cannot create a profile for another account")

    if await _profile_for_clerk_user(db, user_id) is not None:
        raise HTTPException(
            status_code=409,
            detail="A profile already exists for this account. Use GET /api/profile/by-clerk/{clerk_user_id}.",
        )

    data = payload.model_dump(exclude={"clerk_user_id"})
    data["education"] = [entry.model_dump() for entry in payload.education]
    data["experience"] = [entry.model_dump() for entry in payload.experience]
    user = await _get_or_create_user(
        db,
        clerk_user_id=user_id,
        email=await fetch_verified_email(user_id),
        full_name=payload.full_name,
    )

    profile = StudentProfile(**data, user_id=user.id)
    db.add(profile)
    await db.commit()
    await db.refresh(profile)
    return profile


@router.get("/by-clerk/{clerk_user_id}", response_model=ProfileOut)
async def get_profile_by_clerk(
    clerk_user_id: str,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
) -> StudentProfile:
    if clerk_user_id != user_id:
        raise HTTPException(status_code=403, detail="Cannot view another account's profile")
    profile = await _profile_for_clerk_user(db, user_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="No profile linked to this account yet")
    return profile


@router.get("/{student_id}", response_model=ProfileOut)
async def get_profile(
    student_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
) -> StudentProfile:
    return await get_owned_profile(db, student_id, user_id)


async def _invalidate_plans_for_new_goal(db: AsyncSession, profile_id: uuid.UUID) -> None:
    """Mark the profile's active roadmap/curriculum as superseded when its
    target_role changes, so old-goal content stops being served.

    Both GET endpoints already filter to status == "active" (roadmap.py's
    latest_roadmap, learning.py's latest), so this alone hides the stale
    plan immediately: the roadmap page 404s and auto-regenerates for the new
    goal, and the learning page falls back to its normal "no curriculum yet"
    prompt. The underlying skill-gap snapshot isn't touched here — it's
    recomputed lazily, on demand, by get_or_create_current_snapshot() the
    next time a roadmap/curriculum is actually generated.
    """
    await db.execute(
        update(Roadmap)
        .where(Roadmap.profile_id == profile_id, Roadmap.status == "active")
        .values(status="replanned")
    )
    await db.execute(
        update(LearningCurriculum)
        .where(LearningCurriculum.profile_id == profile_id, LearningCurriculum.status == "active")
        .values(status="replanned")
    )


@router.patch("/{student_id}", response_model=ProfileOut)
async def update_profile(
    student_id: uuid.UUID,
    payload: ProfilePatch,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_current_user_id),
) -> StudentProfile:
    profile = await get_owned_profile(db, student_id, user_id)

    data = payload.model_dump(exclude_unset=True)

    if "education" in data and data["education"] is not None:
        data["education"] = [entry.model_dump() for entry in payload.education or []]
    if "experience" in data and data["experience"] is not None:
        data["experience"] = [entry.model_dump() for entry in payload.experience or []]

    profile_meta = data.pop("profile_meta", None)
    settings_meta = data.pop("settings_meta", None)

    goal_changed = "target_role" in data and data["target_role"] and data["target_role"] != profile.target_role

    for field, value in data.items():
        setattr(profile, field, value)

    if profile_meta is not None:
        profile.profile_meta = _deep_merge(profile.profile_meta or {}, profile_meta)
    if settings_meta is not None:
        profile.settings_meta = _deep_merge(profile.settings_meta or {}, settings_meta)

    if goal_changed:
        await _invalidate_plans_for_new_goal(db, profile.id)

    await db.commit()
    await db.refresh(profile)
    return profile


@router.post(
    "/upload-resume",
    response_model=ResumeParseResult,
    dependencies=[Depends(get_current_user_id)],
)
async def upload_resume(file: UploadFile = File(...)) -> ResumeParseResult:
    """Extract profile fields from a PDF/DOCX resume.

    Parsed data is returned for the student to review — nothing is saved until
    they confirm via POST /api/profile with skills_source='cv'.
    """
    content = await file.read()
    if len(content) > MAX_RESUME_BYTES:
        raise HTTPException(status_code=413, detail="Resume larger than 5 MB")

    try:
        text, extraction = await extract_text(file.filename or "", content)
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=422, detail="Could not read that file — is it a valid PDF/DOCX?")

    if len(text.strip()) < 50:
        raise HTTPException(
            status_code=422,
            detail="Could not extract enough text from the resume.",
        )

    parsed, warnings = await parse_cv(text)
    return ResumeParseResult(
        filename=file.filename or "resume",
        full_name=parsed.full_name,
        email=parsed.email,
        phone=parsed.phone,
        summary=parsed.summary,
        years_of_experience=parsed.years_of_experience,
        education=parsed.education,
        experience=parsed.experience,
        skills=parsed.skills,
        suggested_target_role=parsed.suggested_target_role,
        extraction=extraction,
        parse_warnings=warnings,
    )
