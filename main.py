"""
main.py
────────
FastAPI application factory and entry point.

Run with:
  uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
"""

import sys
import os

# Ensure project root is on sys.path when running directly
sys.path.insert(0, os.path.dirname(__file__))

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from routes import router, get_verifier
from setting import get_settings
from logger import setup_logging, get_logger
from exception import KYCBaseException

settings = get_settings()
setup_logging()
logger = get_logger(__name__)


# ── Lifespan ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up heavy models at startup so first request isn't slow."""
    logger.info("startup_warming_models", env=settings.app_env)
    try:
        get_verifier()  # Initialise singleton — loads DeepFace models
        logger.info("startup_complete")
    except Exception as exc:
        logger.error("startup_failed", error=str(exc))
    yield
    logger.info("shutdown")


# ── App factory ───────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="KYC Face Verification Service",
        description=(
            "Production-grade identity verification API.\n\n"
            "Compares Aadhaar card photo, PAN card photo, and live selfie "
            "using multi-model face recognition with anti-spoofing."
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # ── CORS ─────────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],   # Tighten in production
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Global exception handlers ─────────────────────────────────────────────
    @app.exception_handler(KYCBaseException)
    async def kyc_exception_handler(request: Request, exc: KYCBaseException):
        return JSONResponse(
            status_code=exc.http_status,
            content={
                "error_code": exc.error_code,
                "message":    exc.message,
                "detail":     exc.detail,
            },
        )

    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception):
        logger.exception("unhandled", error=str(exc))
        return JSONResponse(
            status_code=500,
            content={"error_code": "INTERNAL_ERROR", "message": "Internal server error."},
        )

    # ── Router ────────────────────────────────────────────────────────────────
    app.include_router(router, prefix="/api/v1")

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.app_host,
        port=settings.app_port,
        workers=settings.app_workers,
        reload=(settings.app_env == "development"),
    )