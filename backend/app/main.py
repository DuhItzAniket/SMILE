"""SMILE 2.0 FastAPI application entry point."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import analytics, assessments, audit, auth, children, copilot, fhir, referrals, sync
from app.config import get_settings
from app.db.session import SessionLocal, init_db
from app.services.onnx_predictor import get_predictor
from app.services.seed import seed_demo_data


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    init_db()
    if settings.seed_demo:
        with SessionLocal() as db:
            seed_demo_data(db)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title="SMILE 2.0 API",
        description=(
            "Smart Monitoring & Intelligent Learning Environment — open, FHIR R4-native, "
            "offline-first early childhood development (0-72 mo) platform with WHO GSED D-score/DAZ, "
            "calibrated monotonic ONNX risk modeling, and Mondrian conformal abstention."
        ),
        version="2.0.0-alpha",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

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
            "service": "SMILE 2.0 API",
            "version": "2.0.0-alpha",
            "docs": "/docs",
            "fhir_metadata": "/fhir/R4/metadata",
        }

    @application.get("/health")
    def health():
        pred = get_predictor()
        return {
            "status": "healthy",
            "version": "2.0.0-alpha",
            "ai_mode": settings.ai_mode,
            "onnx_model_loaded": pred is not None,
            "model_version": pred.model_version if pred else None,
        }

    return application


app = create_app()
