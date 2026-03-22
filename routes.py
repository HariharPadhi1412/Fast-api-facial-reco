"""
api/routes.py
──────────────
FastAPI routes for the KYC verification service.

Endpoints:
  POST /verify       — Upload Aadhaar, PAN, selfie → verification report
  GET  /health       — Liveness probe
  GET  /metrics      — Prometheus metrics (basic)
"""

import os
import uuid
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, UploadFile, HTTPException, Query, Depends
from fastapi.responses import JSONResponse

from schema import VerificationResponse, HealthResponse
from verifier import KYCVerifier
from setting import get_settings
from logger import get_logger
from exception import KYCBaseException

settings = get_settings()
logger   = get_logger(__name__)
router   = APIRouter()

# Singleton verifier (model weights loaded once at startup)
_verifier: KYCVerifier | None = None


def get_verifier() -> KYCVerifier:
    global _verifier
    if _verifier is None:
        _verifier = KYCVerifier()
    return _verifier


# ── Helpers ───────────────────────────────────────────────────────────────────

def _save_upload(upload: UploadFile, dest_dir: str) -> str:
    """Persist an UploadFile to disk, returning its path."""
    ext  = Path(upload.filename or "file.jpg").suffix.lower() or ".jpg"
    name = f"{uuid.uuid4().hex}{ext}"
    path = os.path.join(dest_dir, name)
    with open(path, "wb") as f:
        shutil.copyfileobj(upload.file, f)
    return path


def _validate_content_type(upload: UploadFile, label: str) -> None:
    allowed_mime = {
        "image/jpeg", "image/jpg", "image/png",
        "image/webp", "application/octet-stream",
    }
    if upload.content_type and upload.content_type not in allowed_mime:
        raise HTTPException(
            status_code=415,
            detail=f"{label}: unsupported content type '{upload.content_type}'.",
        )


# ── Routes ────────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check():
    return HealthResponse(status="ok", environment=settings.app_env)


@router.post(
    "/verify",
    response_model=VerificationResponse,
    tags=["kyc"],
    summary="Verify identity across Aadhaar, PAN, and selfie",
    description=(
        "Upload three images: Aadhaar card, PAN card, and a live selfie. "
        "The service runs a multi-model face verification pipeline and returns "
        "a structured verdict.\n\n"
        "**relaxed_mode**: Set to `true` when the ID photos may be significantly "
        "older than the selfie (age-gap compensation)."
    ),
)

async def verify_identity(
    aadhaar: UploadFile = File(..., description="Aadhaar card image"),
    pan:     UploadFile = File(..., description="PAN card image"),
    selfie:  UploadFile = File(..., description="Live selfie image"),
    relaxed_mode: bool  = Query(False, description="Use relaxed thresholds for age-gap"),
    request_id: str     = Query(default_factory=lambda: uuid.uuid4().hex),
    verifier: KYCVerifier = Depends(get_verifier),
):
    # Validate MIME types
    for upload, label in [(aadhaar, "aadhaar"), (pan, "pan"), (selfie, "selfie")]:
        _validate_content_type(upload, label)

    # Save uploads to a temporary directory
    tmp_dir = tempfile.mkdtemp(prefix="kyc_upload_")
    try:
        aadhaar_path = _save_upload(aadhaar, tmp_dir)
        pan_path     = _save_upload(pan,     tmp_dir)
        selfie_path  = _save_upload(selfie,  tmp_dir)

        logger.info(
            "request_received",
            request_id=request_id,
            aadhaar=aadhaar.filename,
            pan=pan.filename,
            selfie=selfie.filename,
        )

        report = verifier.verify(
            aadhaar_path=aadhaar_path,
            pan_path=pan_path,
            selfie_path=selfie_path,
            request_id=request_id,
            relaxed_mode=relaxed_mode,
        )

        status_code = 200 if report.verdict != "ERROR" else 500
        return JSONResponse(status_code=status_code, content=report.to_dict())

    except KYCBaseException as exc:
        logger.warning(
            "kyc_exception",
            request_id=request_id,
            error_code=exc.error_code,
            message=exc.message,
        )
        raise HTTPException(status_code=exc.http_status, detail={
            "error_code": exc.error_code,
            "message":    exc.message,
            "detail":     exc.detail,
        })

    except Exception as exc:
        logger.exception("unhandled_exception", request_id=request_id, error=str(exc))
        raise HTTPException(status_code=500, detail="Internal server error.")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)