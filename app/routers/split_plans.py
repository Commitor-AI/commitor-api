from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.dependencies.auth import get_current_user_from_api_key
from app.models.user import User
from app.schemas.split_plan import (
    CompleteSplitPlanRequest,
    CreateSplitPlanRequest,
    CreateSplitPlanResponse,
    SplitPlanResponse,
)
from app.services.split_plans import (
    complete_split_plan,
    create_split_plan,
    get_split_plan,
)

router = APIRouter()


@router.post(
    "",
    response_model=CreateSplitPlanResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_plan(
    payload: CreateSplitPlanRequest,
    user: User = Depends(get_current_user_from_api_key),
    db: AsyncSession = Depends(get_db),
) -> CreateSplitPlanResponse:
    return await create_split_plan(db, user, payload)


@router.get("/{code}", response_model=SplitPlanResponse)
async def read_plan(
    code: str,
    user: User = Depends(get_current_user_from_api_key),
    db: AsyncSession = Depends(get_db),
) -> SplitPlanResponse:
    return await get_split_plan(db, user, code)


@router.post("/{code}/complete", response_model=SplitPlanResponse)
async def complete_plan(
    code: str,
    payload: CompleteSplitPlanRequest,
    user: User = Depends(get_current_user_from_api_key),
    db: AsyncSession = Depends(get_db),
) -> SplitPlanResponse:
    return await complete_split_plan(db, user, code, payload)
