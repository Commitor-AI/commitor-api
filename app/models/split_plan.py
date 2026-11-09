import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import DateTime, ForeignKey, Integer, JSON, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

if TYPE_CHECKING:
    from app.models.user import User


class SplitPlan(Base):
    """A PR split plan the bot hands to the CLI via a short code.

    The bot stores the analyzer's groups here after a PR is found to
    bundle unrelated changes. The CLI redeems the code, validates the
    groups against the local diff, and creates the split commits.
    """

    __tablename__ = "split_plans"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    # Normalized, separator-free code (uppercase letters + digits).
    # `format_code` renders the human-friendly grouped form.
    code: Mapped[str] = mapped_column(String(24), unique=True, index=True)

    repo_full_name: Mapped[str] = mapped_column(String(200))
    pr_number: Mapped[int] = mapped_column(Integer)
    pr_title: Mapped[str] = mapped_column(String(500), default="")
    base_ref: Mapped[str] = mapped_column(String(255))
    head_ref: Mapped[str] = mapped_column(String(255))
    base_sha: Mapped[str | None] = mapped_column(String(64))
    head_sha: Mapped[str | None] = mapped_column(String(64))

    # List of ChangeGroup dicts (files, partial_files, commit_message,
    # rationale) exactly as the analyzer returned them.
    groups: Mapped[list] = mapped_column(JSON, default=list)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    applied_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    applied_pr_url: Mapped[str | None] = mapped_column(String(500))

    user: Mapped["User"] = relationship()
