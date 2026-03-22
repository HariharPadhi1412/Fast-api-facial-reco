"""
core/verifier.py
─────────────────
Top-level KYC verification orchestrator.

Coordinates:
  1. Image validation (format, size, extension)
  2. Preprocessing (enhance, normalize)
  3. Face validation (detect, count, liveness)
  4. 3-way face comparison with fallback strategies
  5. Final verdict + structured report
"""

import os
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path

from setting import get_settings
from preprocessor import ImagePreprocessor
from face_validator import FaceValidator
from face_comparator import FaceComparator, PairResult
from logger import get_logger
from exception import (
    FileSizeLimitError,
    UnsupportedFileTypeError,
    KYCBaseException,
)

settings = get_settings()
logger = get_logger(__name__)


@dataclass
class VerificationReport:
    request_id: str
    overall_verified: bool
    verdict: str
    reason: str
    processing_time_ms: int
    pairs: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class KYCVerifier:

    def __init__(self):
        self.preprocessor = ImagePreprocessor()
        self.validator = FaceValidator()
        self.comparator = FaceComparator()

    # ── Public API ────────────────────────────────────────────────────────────

    def verify(
        self,
        aadhaar_path: str,
        pan_path: str,
        selfie_path: str,
        request_id: str | None = None,
        relaxed_mode: bool = False,
    ) -> VerificationReport:
        """
        Full KYC verification pipeline.

        Args:
            aadhaar_path:  Path to Aadhaar card image.
            pan_path:      Path to PAN card image.
            selfie_path:   Path to live selfie image.
            request_id:    Optional correlation ID for tracing.
            relaxed_mode:  If True, uses lenient thresholds for age-gap cases.

        Returns:
            VerificationReport with verdict and full details.
        """
        request_id = request_id or uuid.uuid4().hex
        start_time = time.monotonic()
        warnings: list[str] = []
        temp_files: list[str] = []

        logger.info(
            "verification_started",
            request_id=request_id,
            relaxed_mode=relaxed_mode,
        )

        try:
            # ── Step 1: File validation ──────────────────────────────────────
            for path, label in [
                (aadhaar_path, "aadhaar"),
                (pan_path, "pan"),
                (selfie_path, "selfie"),
            ]:
                self._validate_file(path, label)

            # ── Step 2: Preprocessing ────────────────────────────────────────
            proc_aadhaar = self.preprocessor.preprocess_id_photo(aadhaar_path)
            proc_pan     = self.preprocessor.preprocess_id_photo(pan_path)
            proc_selfie  = self.preprocessor.preprocess_selfie(selfie_path)
            temp_files.extend([proc_aadhaar, proc_pan, proc_selfie])

            # ── Step 3: Face validation ──────────────────────────────────────
            self.validator.validate_id_photo(proc_aadhaar, label="Aadhaar")
            self.validator.validate_id_photo(proc_pan,     label="PAN")
            self.validator.validate_selfie(proc_selfie)

            # ── Step 4: 3-way comparison ─────────────────────────────────────
            pair_results: list[PairResult] = self.comparator.compare_three_way(
                aadhaar_path=proc_aadhaar,
                pan_path=proc_pan,
                selfie_path=proc_selfie,
                relaxed=relaxed_mode,
            )

            # ── Step 5: Determine verdict ────────────────────────────────────
            all_verified = all(p.verified for p in pair_results)
            failed_pairs = [p.label for p in pair_results if not p.verified]
            fallback_used = any(p.used_fallback for p in pair_results)

            if fallback_used:
                warnings.append(
                    "Facial hair detected — lower-face masking was applied "
                    "during one or more comparisons."
                )

            if all_verified:
                verdict = "VERIFIED"
                reason  = "All three document-selfie pairs confirmed the same identity."
            else:
                verdict = "MISMATCH"
                reason  = f"Identity mismatch detected in: {', '.join(failed_pairs)}."

            elapsed_ms = int((time.monotonic() - start_time) * 1000)

            report = VerificationReport(
                request_id=request_id,
                overall_verified=all_verified,
                verdict=verdict,
                reason=reason,
                processing_time_ms=elapsed_ms,
                pairs=[
                    {
                        "label":         p.label,
                        "verified":      p.verified,
                        "avg_distance":  p.avg_distance,
                        "agreement":     p.agreement,
                        "used_fallback": p.used_fallback,
                        "models": [
                            {
                                "model":    mr.model,
                                "distance": mr.distance,
                                "threshold":mr.threshold,
                                "verified": mr.verified,
                                "error":    mr.error,
                            }
                            for mr in p.model_results
                        ],
                    }
                    for p in pair_results
                ],
                warnings=warnings,
            )

            logger.info(
                "verification_complete",
                request_id=request_id,
                verdict=verdict,
                elapsed_ms=elapsed_ms,
            )
            return report

        except KYCBaseException:
            raise

        except Exception as exc:
            elapsed_ms = int((time.monotonic() - start_time) * 1000)
            logger.exception("verification_unexpected_error", request_id=request_id, error=str(exc))
            return VerificationReport(
                request_id=request_id,
                overall_verified=False,
                verdict="ERROR",
                reason="An unexpected error occurred during verification.",
                processing_time_ms=elapsed_ms,
                error=str(exc),
            )

        finally:
            self.preprocessor.cleanup(*temp_files)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _validate_file(self, path: str, label: str) -> None:
        if not os.path.exists(path):
            raise FileNotFoundError(f"{label} file not found: {path}")

        size = os.path.getsize(path)
        if size > settings.max_file_size_bytes:
            raise FileSizeLimitError(
                f"{label} file exceeds {settings.max_file_size_mb} MB limit.",
                detail=f"File size: {size / 1024 / 1024:.1f} MB",
            )

        ext = Path(path).suffix.lstrip(".").lower()
        if ext not in settings.allowed_ext_set:
            raise UnsupportedFileTypeError(
                f"{label} has unsupported file type: .{ext}",
                detail=f"Allowed types: {settings.allowed_extensions}",
            )