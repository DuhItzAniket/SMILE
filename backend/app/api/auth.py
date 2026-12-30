"""Authentication & profile endpoints (/api/v2/auth)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import User
from app.db.session import get_db
from app.security.auth import (
    create_access_token,
    get_current_user,
    hash_password,
    record_audit_event,
    verify_password,
)

router = APIRouter(prefix="/api/v2/auth", tags=["Auth"])


class LoginRequest(BaseModel):
    username: str
    password: str


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    full_name: str = Field(min_length=2, max_length=120)
    email: str | None = None
    password: str = Field(min_length=8, max_length=128)
    role: str = "chw"
    jurisdiction: str = "GLOBAL"
    preferred_language: str = "en"


def _user_dto(u: User) -> dict:
    return {
        "id": u.id,
        "username": u.username,
        "full_name": u.full_name,
        "email": u.email,
        "role": u.role,
        "jurisdiction": u.jurisdiction,
        "preferred_language": u.preferred_language,
    }


@router.post("/login")
def login(body: LoginRequest, db: Session = Depends(get_db)):
    user = db.execute(select(User).where(User.username == body.username.strip())).scalar_one_or_none()
    if user is None or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password")
    token = create_access_token(user)
    record_audit_event(db, user, "auth.login", "user", user.id, {"role": user.role})
    db.commit()
    return {"access_token": token, "token_type": "bearer", "user": _user_dto(user)}


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(body: RegisterRequest, db: Session = Depends(get_db)):
    allowed_self = {"chw", "parent", "clinician", "supervisor"}
    role = body.role.strip().lower()
    if role not in allowed_self:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Role must be one of {sorted(allowed_self)}")
    exists = db.execute(select(User).where(User.username == body.username.strip())).scalar_one_or_none()
    if exists:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Username already exists")

    user = User(
        username=body.username.strip(),
        full_name=body.full_name.strip(),
        email=body.email,
        password_hash=hash_password(body.password),
        role=role,
        jurisdiction=body.jurisdiction.upper(),
        preferred_language=body.preferred_language,
    )
    db.add(user)
    db.flush()
    record_audit_event(db, user, "auth.register", "user", user.id, {"role": user.role})
    db.commit()
    return {"access_token": create_access_token(user), "token_type": "bearer", "user": _user_dto(user)}


@router.get("/me")
def me(user: User = Depends(get_current_user)):
    return _user_dto(user)
