"""Relational data models for SMILE (FHIR-aligned, tiered consent, token revocation, SHA-256 hash-chained audit)."""

from __future__ import annotations

import uuid
from datetime import date, datetime, timezone

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_uuid() -> str:
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str | None] = mapped_column(String(160), unique=True, nullable=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    # Roles: chw | parent | clinician | supervisor | admin
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="chw", index=True)
    jurisdiction: Mapped[str] = mapped_column(String(32), nullable=False, default="GLOBAL")
    preferred_language: Mapped[str] = mapped_column(String(12), nullable=False, default="en")
    failed_login_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    password_changed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class RevokedToken(Base):
    """Server-side JTI revocation store for logout and one-time refresh token rotation."""

    __tablename__ = "revoked_tokens"

    jti: Mapped[str] = mapped_column(String(64), primary_key=True)
    token_type: Mapped[str] = mapped_column(String(16), nullable=False)  # access | refresh
    user_id: Mapped[str | None] = mapped_column(String(36), index=True, nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    reason: Mapped[str] = mapped_column(String(48), nullable=False, default="logout")


class Child(Base):
    __tablename__ = "children"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    external_code: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    caregiver_name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    birth_date: Mapped[date] = mapped_column(Date, nullable=False)
    sex: Mapped[str] = mapped_column(String(16), nullable=False)  # male | female
    gestational_age_weeks: Mapped[float] = mapped_column(Float, nullable=False, default=40.0)
    country_code: Mapped[str] = mapped_column(String(8), nullable=False, default="IND", index=True)
    region_label: Mapped[str | None] = mapped_column(String(120), nullable=True)
    preferred_language: Mapped[str] = mapped_column(String(12), nullable=False, default="en")
    registered_by: Mapped[str | None] = mapped_column(String(36), ForeignKey("users.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    consent: Mapped["Consent | None"] = relationship("Consent", back_populates="child", uselist=False, cascade="all, delete-orphan")
    assessments: Mapped[list["Assessment"]] = relationship("Assessment", back_populates="child", cascade="all, delete-orphan")
    referrals: Mapped[list["Referral"]] = relationship("Referral", back_populates="child", cascade="all, delete-orphan")


class Consent(Base):
    """Tiered, revocable parental consent aligned with GDPR Art. 8/9, COPPA, and India DPDP Act §9."""

    __tablename__ = "consents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    child_id: Mapped[str] = mapped_column(String(36), ForeignKey("children.id"), unique=True, nullable=False)
    guardian_name: Mapped[str] = mapped_column(String(120), nullable=False)
    relationship_to_child: Mapped[str] = mapped_column(String(40), nullable=False, default="parent")
    jurisdiction: Mapped[str] = mapped_column(String(32), nullable=False, default="GLOBAL")
    scope_service: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    scope_ai_triage: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    scope_video_keypoints: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    scope_research_export: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    scope_data_sharing: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_by: Mapped[str | None] = mapped_column(String(36), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    child: Mapped["Child"] = relationship("Child", back_populates="consent")


class Assessment(Base):
    __tablename__ = "assessments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    client_uuid: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False, default=_new_uuid)
    child_id: Mapped[str] = mapped_column(String(36), ForeignKey("children.id"), index=True, nullable=False)
    assessed_by: Mapped[str | None] = mapped_column(String(36), ForeignKey("users.id"), nullable=True)
    assessed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    channel: Mapped[str] = mapped_column(String(24), default="chw_app")

    # Age & Anthropometry
    chronological_months: Mapped[float] = mapped_column(Float, nullable=False)
    corrected_months: Mapped[float] = mapped_column(Float, nullable=False)
    used_corrected_age: Mapped[bool] = mapped_column(Boolean, default=False)
    weight_kg: Mapped[float | None] = mapped_column(Float, nullable=True)
    length_height_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    position: Mapped[str | None] = mapped_column(String(4), nullable=True)
    head_circ_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    muac_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    hemoglobin_g_dl: Mapped[float | None] = mapped_column(Float, nullable=True)
    haz: Mapped[float | None] = mapped_column(Float, nullable=True)
    waz: Mapped[float | None] = mapped_column(Float, nullable=True)
    whz: Mapped[float | None] = mapped_column(Float, nullable=True)
    hcz: Mapped[float | None] = mapped_column(Float, nullable=True)
    muacz: Mapped[float | None] = mapped_column(Float, nullable=True)
    growth_summary: Mapped[dict] = mapped_column(JSON, default=dict)

    # Psychometrics (D-score / DAZ) & Instruments
    dscore_key: Mapped[str] = mapped_column(String(24), default="gsed2510")
    item_responses: Mapped[dict] = mapped_column(JSON, default=dict)
    n_items: Mapped[int] = mapped_column(Integer, default=0)
    d_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    d_sem: Mapped[float | None] = mapped_column(Float, nullable=True)
    daz: Mapped[float | None] = mapped_column(Float, nullable=True)
    daz_corrected: Mapped[float | None] = mapped_column(Float, nullable=True)
    domain_residuals: Mapped[dict] = mapped_column(JSON, default=dict)
    mchat_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    mchat_band: Mapped[str | None] = mapped_column(String(24), nullable=True)
    parent_concern: Mapped[str] = mapped_column(String(24), default="none")
    lost_previously_acquired_skills: Mapped[bool] = mapped_column(Boolean, default=False)
    caregiver_phq2_score: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Rules, Multi-Head ML & Fusion outputs
    red_flags: Mapped[list] = mapped_column(JSON, default=list)
    rule_triage: Mapped[str] = mapped_column(String(32), nullable=False)
    ai_mode: Mapped[str] = mapped_column(String(16), default="active")
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    ml_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    ml_raw_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    ml_severe_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    predicted_next_daz: Mapped[float | None] = mapped_column(Float, nullable=True)
    predicted_next_daz_ci90: Mapped[list] = mapped_column(JSON, default=list)
    conformal_set: Mapped[list] = mapped_column(JSON, default=list)
    conformal_abstained: Mapped[bool] = mapped_column(Boolean, default=False)
    explanations: Mapped[list] = mapped_column(JSON, default=list)
    final_triage: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    recommended_activities: Mapped[list] = mapped_column(JSON, default=list)
    video_qc_summary: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    child: Mapped["Child"] = relationship("Child", back_populates="assessments")


class Referral(Base):
    """Closed-loop referral tracking with 45-day evaluation & 90-day support SLA timers."""

    __tablename__ = "referrals"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    child_id: Mapped[str] = mapped_column(String(36), ForeignKey("children.id"), index=True, nullable=False)
    assessment_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("assessments.id"), nullable=True)
    urgency: Mapped[str] = mapped_column(String(24), nullable=False, default="priority_30d")
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    target_service: Mapped[str] = mapped_column(String(120), nullable=False, default="Developmental Pediatrics / Early Intervention")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="created", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    scheduled_for: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    evaluation_completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    support_started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    clinician_reference_outcome: Mapped[str | None] = mapped_column(String(64), nullable=True)
    clinician_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    child: Mapped["Child"] = relationship("Child", back_populates="referrals")


class AuditEvent(Base):
    """Append-only SHA-256 hash-chained audit ledger for tamper-evident accountability."""

    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_uuid: Mapped[str] = mapped_column(String(36), unique=True, default=_new_uuid)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    actor_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    actor_role: Mapped[str] = mapped_column(String(32), nullable=False, default="system")
    action: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    entity_type: Mapped[str] = mapped_column(String(48), nullable=False)
    entity_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    prev_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    event_hash: Mapped[str] = mapped_column(String(64), nullable=False)
