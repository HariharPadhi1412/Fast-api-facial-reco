"""
api/schemas.py
───────────────
Pydantic models for request validation and API response serialisation.
"""

from pydantic import BaseModel, Field
from typing import Optional


class ModelVerificationDetail(BaseModel):
    model: str
    distance: float
    threshold: float
    verified: bool
    error: Optional[str] = None


class PairVerificationResult(BaseModel):
    label: str
    verified: bool
    avg_distance: float
    agreement: str
    used_fallback: bool
    models: list[ModelVerificationDetail]


class VerificationResponse(BaseModel):
    request_id: str
    overall_verified: bool
    verdict: str  # VERIFIED | MISMATCH | ERROR
    reason: str
    processing_time_ms: int
    pairs: list[PairVerificationResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    environment: str
    version: str = "1.0.0"