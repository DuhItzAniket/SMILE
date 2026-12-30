"""Grounded WHO/UNICEF/CDC co-pilot endpoint (/api/v2/copilot)."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.db.models import User
from app.security.auth import get_current_user
from app.services.copilot_rag import ask_copilot

router = APIRouter(prefix="/api/v2/copilot", tags=["Co-Pilot"])


class CopilotRequest(BaseModel):
    question: str
    child_age_months: float | None = None
    language: str = "en"


@router.post("/ask")
def copilot_ask(body: CopilotRequest, _user: User = Depends(get_current_user)):
    return ask_copilot(
        question=body.question,
        child_age_months=body.child_age_months,
        language=body.language,
    )
