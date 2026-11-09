"""Short-code redemption for PR split plans.

The GitHub bot creates a plan after the analyzer says a PR bundles
unrelated changes. The plan is keyed by a human-friendly code the user
pastes into `commitor apply <code>`. Codes are scoped to the account
that created them, so another account can't redeem them.
"""

import re
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.models.split_plan import SplitPlan
from app.models.user import User
from app.schemas.split_plan import (
    CompleteSplitPlanRequest,
    CreateSplitPlanRequest,
    CreateSplitPlanResponse,
    SplitPlanResponse,
)

# Unambiguous alphabet: no I/O/0/1 to make a pasted or typed code easy
# to read. 32 symbols × 12 chars = 60 bits, plenty for temporary codes.
_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_CODE_LEN = 12
_CODE_RE = re.compile(r"[^A-Z0-9]")
_GROUP = 4


def normalize_code(raw: str) -> str:
    """Uppercase and strip separators so `abcd-efgh` == `ABCDEFGH`."""
    return _CODE_RE.sub("", raw.strip().upper())


def format_code(stored: str) -> str:
    """Human-friendly grouped form: `ABCD-EFGH-IJKL`."""
    return "-".join(
        stored[i : i + _GROUP] for i in range(0, len(stored), _GROUP)
    )


def _generate_code() -> str:
    return "".join(secrets.choice(_ALPHABET) for _ in range(_CODE_LEN))


def _as_utc(value: datetime) -> datetime:
    """SQLite returns naive datetimes even for timezone-aware columns."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _to_response(plan: SplitPlan) -> SplitPlanResponse:
    return SplitPlanResponse(
        code=format_code(plan.code),
        repo_full_name=plan.repo_full_name,
        pr_number=plan.pr_number,
        pr_title=plan.pr_title,
        base_ref=plan.base_ref,
        head_ref=plan.head_ref,
        base_sha=plan.base_sha,
        head_sha=plan.head_sha,
        groups=plan.groups,
        created_at=plan.created_at,
        expires_at=plan.expires_at,
        applied=plan.applied_at is not None,
        applied_pr_url=plan.applied_pr_url,
    )


async def create_split_plan(
    db: AsyncSession,
    user: User,
    payload: CreateSplitPlanRequest,
) -> CreateSplitPlanResponse:
    settings = get_settings()
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(hours=settings.split_plan_ttl_hours)

    # Collisions are astronomically unlikely, but a unique constraint
    # failure would be a confusing 500 — retry a few times instead.
    for _ in range(5):
        code = _generate_code()
        existing = await db.execute(select(SplitPlan.id).where(SplitPlan.code == code))
        if existing.scalar_one_or_none() is not None:
            continue

        plan = SplitPlan(
            user_id=user.id,
            code=code,
            repo_full_name=payload.repo_full_name,
            pr_number=payload.pr_number,
            pr_title=payload.pr_title,
            base_ref=payload.base_ref,
            head_ref=payload.head_ref,
            base_sha=payload.base_sha,
            head_sha=payload.head_sha,
            groups=[group.model_dump() for group in payload.groups],
            expires_at=expires_at,
        )
        db.add(plan)
        await db.commit()
        await db.refresh(plan)
        return CreateSplitPlanResponse(
            code=format_code(plan.code),
            expires_at=plan.expires_at,
        )

    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Could not allocate a split-plan code — try again",
    )


async def get_split_plan(
    db: AsyncSession,
    user: User,
    raw_code: str,
) -> SplitPlanResponse:
    code = normalize_code(raw_code)
    if not code:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Split plan not found — check the code and try again",
        )

    result = await db.execute(
        select(SplitPlan).where(SplitPlan.code == code, SplitPlan.user_id == user.id)
    )
    plan = result.scalar_one_or_none()
    if plan is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Split plan not found — check the code and try again",
        )

    if _as_utc(plan.expires_at) <= datetime.now(timezone.utc):
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="This split-plan code has expired — re-run the PR analysis to get a fresh one",
        )

    return _to_response(plan)


async def complete_split_plan(
    db: AsyncSession,
    user: User,
    raw_code: str,
    payload: CompleteSplitPlanRequest,
) -> SplitPlanResponse:
    plan_response = await get_split_plan(db, user, raw_code)
    code = normalize_code(raw_code)

    result = await db.execute(
        select(SplitPlan).where(SplitPlan.code == code, SplitPlan.user_id == user.id)
    )
    plan = result.scalar_one()
    if plan.applied_at is None:
        plan.applied_at = datetime.now(timezone.utc)
        plan.applied_pr_url = payload.pr_url
        await db.commit()
        await db.refresh(plan)

    return _to_response(plan)
