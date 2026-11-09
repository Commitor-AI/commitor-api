from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.database import Base
from app.models import User
from app.models.split_plan import SplitPlan
from app.schemas.analyze import ChangeGroup
from app.schemas.split_plan import CompleteSplitPlanRequest, CreateSplitPlanRequest
from app.services.split_plans import (
    complete_split_plan,
    create_split_plan,
    format_code,
    get_split_plan,
    normalize_code,
)


def _groups() -> list[ChangeGroup]:
    return [
        ChangeGroup(
            files=["src/auth/login.py"],
            commit_message="feat(auth): add login",
            rationale="auth change",
        ),
        ChangeGroup(
            files=["src/billing/invoice.py"],
            commit_message="feat(billing): add invoice",
            rationale="billing change",
        ),
    ]


def _payload() -> CreateSplitPlanRequest:
    return CreateSplitPlanRequest(
        repo_full_name="acme/widgets",
        pr_number=42,
        pr_title="Add auth and billing",
        base_ref="main",
        head_ref="feature/mixed",
        base_sha="a" * 40,
        head_sha="b" * 40,
        groups=_groups(),
    )


def test_normalize_and_format_code_are_inverse():
    stored = "ABCDEFGHJKLM"
    formatted = format_code(stored)
    assert formatted == "ABCD-EFGH-JKLM"
    assert normalize_code(formatted) == stored
    assert normalize_code("  abcd-efgh-jklm ") == stored


@pytest.mark.asyncio
async def test_create_get_and_complete_plan():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as db:
        user = User(email="dev@example.com", hashed_password="x")
        db.add(user)
        await db.commit()
        await db.refresh(user)

        created = await create_split_plan(db, user, _payload())
        assert created.code.count("-") == 2

        fetched = await get_split_plan(db, user, created.code.lower())
        assert fetched.repo_full_name == "acme/widgets"
        assert fetched.pr_number == 42
        assert len(fetched.groups) == 2
        assert fetched.applied is False

        completed = await complete_split_plan(
            db,
            user,
            created.code,
            CompleteSplitPlanRequest(pr_url="https://github.com/acme/widgets/pull/99"),
        )
        assert completed.applied is True
        assert completed.applied_pr_url == "https://github.com/acme/widgets/pull/99"

    await engine.dispose()


@pytest.mark.asyncio
async def test_plan_is_scoped_to_its_owner():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as db:
        owner = User(email="owner@example.com", hashed_password="x")
        other = User(email="other@example.com", hashed_password="x")
        db.add_all([owner, other])
        await db.commit()
        await db.refresh(owner)
        await db.refresh(other)

        created = await create_split_plan(db, owner, _payload())

        with pytest.raises(HTTPException) as exc:
            await get_split_plan(db, other, created.code)
        assert exc.value.status_code == 404

    await engine.dispose()


@pytest.mark.asyncio
async def test_expired_plan_returns_gone():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as db:
        user = User(email="dev@example.com", hashed_password="x")
        db.add(user)
        await db.commit()
        await db.refresh(user)

        created = await create_split_plan(db, user, _payload())
        stored = normalize_code(created.code)

        plan = (
            await db.execute(select(SplitPlan).where(SplitPlan.code == stored))
        ).scalar_one()
        plan.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        await db.commit()

        with pytest.raises(HTTPException) as exc:
            await get_split_plan(db, user, created.code)
        assert exc.value.status_code == 410

    await engine.dispose()
