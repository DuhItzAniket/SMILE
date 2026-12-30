"""SMILE FastAPI application entry point with HTTP security headers & hardened config."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api import analytics, assessments, audit, auth, children, copilot, fhir, referrals, sync
from app.config import get_settings
from app.db.session import SessionLocal, init_db
from app.services.foundation_predictor import get_foundation_status
from app.services.onnx_predictor import get_predictor
from app.services.seed import seed_demo_data


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    # Fail fast in production if SMILE_SECRET_KEY is missing or weak
    _ = settings.effective_secret_key
    init_db()
    if settings.demo_enabled:
        with SessionLocal() as db:
            seed_demo_data(db)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title="SMILE API",
        description=(
            "Smart Monitoring & Intelligent Learning Environment — open, HL7 FHIR R4-native, "
            "offline-first early childhood development (0–72 mo) platform with WHO GSED D-score/DAZ, "
            "multi-head stacked monotone ONNX ensemble, and Mondrian conformal abstention."
        ),
        version="2.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def security_headers_middleware(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(self), microphone=(self), geolocation=()"
        if request.url.path.startswith(("/api/", "/fhir/")):
            response.headers["Cache-Control"] = "no-store"
        return response

    for router in (
        auth.router,
        children.router,
        assessments.router,
        sync.router,
        referrals.router,
        copilot.router,
        analytics.router,
        audit.router,
        fhir.router,
    ):
        application.include_router(router)

    @application.get("/")
    def root():
        return {
            "service": "SMILE API",
            "version": "2.0.0",
            "docs": "/docs",
            "fhir_metadata": "/fhir/R4/metadata",
        }

    @application.get("/health")
    def health():
        pred = get_predictor()
        return {
            "status": "healthy",
            "version": "2.0.0",
            "ai_mode": settings.ai_mode,
            "onnx_model_loaded": pred is not None,
            "model_version": pred.model_version if pred else None,
            "ensemble_members": [n for n, _, _, _ in pred.members] if pred else [],
            **get_foundation_status(),
        }

    return application


app = create_app()
