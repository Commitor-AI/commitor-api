from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from app.schemas.analyze import ChangeGroup


class CreateSplitPlanRequest(BaseModel):
    repo_full_name: str = Field(min_length=3, max_length=200)
    pr_number: int = Field(ge=1)
    pr_title: str = Field(default="", max_length=500)
    base_ref: str = Field(min_length=1, max_length=255)
    head_ref: str = Field(min_length=1, max_length=255)
    base_sha: str | None = Field(default=None, max_length=64)
    head_sha: str | None = Field(default=None, max_length=64)
    # These come straight from the PR analyzer. A split plan is only
    # useful when the analyzer actually proposed more than one group.
    groups: list[ChangeGroup] = Field(min_length=2)


class CreateSplitPlanResponse(BaseModel):
    code: str
    expires_at: datetime


class SplitPlanResponse(BaseModel):
    code: str
    repo_full_name: str
    pr_number: int
    pr_title: str
    base_ref: str
    head_ref: str
    base_sha: str | None
    head_sha: str | None
    groups: list[ChangeGroup]
    created_at: datetime
    expires_at: datetime
    applied: bool
    applied_pr_url: str | None


class CompleteSplitPlanRequest(BaseModel):
    pr_url: str | None = Field(default=None, max_length=500)
