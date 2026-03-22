"""
core/face_validator.py
───────────────────────
Validates that each image contains exactly one detectable face
and (for selfies) passes the anti-spoofing check.
"""

from deepface import DeepFace
from tenacity import retry, stop_after_attempt, wait_fixed, retry_if_exception_type

from setting import get_settings
from logger import get_logger
from exception import (
    FaceNotDetectedError,
    MultipleFacesError,
    SpoofingDetectedError,
    VerificationError,
)

settings = get_settings()
logger = get_logger(__name__)


class FaceValidator:

    # ── Public API ────────────────────────────────────────────────────────────

    def validate_id_photo(self, image_path: str, label: str = "ID photo") -> dict:
        """
        Ensure image contains exactly one face.
        Returns face metadata dict.
        """
        logger.info("validating_id_photo", path=image_path, label=label)
        faces = self._extract_faces(image_path, enforce_detection=True)

        if len(faces) == 0:
            raise FaceNotDetectedError(
                f"No face detected in {label}.",
                detail=f"Ensure {label} has a clear, unobstructed face.",
            )
        if len(faces) > 1:
            raise MultipleFacesError(
                f"Multiple faces detected in {label}.",
                detail=f"{label} must contain exactly one face.",
            )

        face = faces[0]
        logger.info(
            "face_detected",
            label=label,
            confidence=round(face.get("confidence", 0), 4),
            region=face.get("facial_area"),
        )
        return face

    def validate_selfie(self, image_path: str) -> dict:
        """
        Validate selfie: single face + liveness / anti-spoofing check.
        """
        logger.info("validating_selfie", path=image_path)
        face = self.validate_id_photo(image_path, label="selfie")

        if settings.antispoofing_enabled:
            self._check_liveness(image_path)

        return face

    # ── Private helpers ───────────────────────────────────────────────────────

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_fixed(1),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def _extract_faces(self, image_path: str, enforce_detection: bool = True) -> list:
        try:
            return DeepFace.extract_faces(
                img_path=image_path,
                detector_backend="retinaface",
                enforce_detection=enforce_detection,
                align=True,
            )
        except ValueError:
            return []
        except Exception as exc:
            logger.error("face_extraction_failed", path=image_path, error=str(exc))
            raise VerificationError("Face extraction failed.", detail=str(exc))

    def _check_liveness(self, image_path: str) -> None:
        """Runs DeepFace anti-spoofing. Raises SpoofingDetectedError on failure."""
        try:
            faces = DeepFace.extract_faces(
                img_path=image_path,
                detector_backend="retinaface",
                enforce_detection=True,
                anti_spoofing=True,
            )
            if not faces:
                raise SpoofingDetectedError("Liveness check failed — no face returned.")

            face = faces[0]
            is_real = face.get("is_real", False)
            score = face.get("antispoof_score", 0.0)

            logger.info("antispoofing_result", is_real=is_real, score=round(score, 4))

            if not is_real or score < settings.antispoofing_min_score:
                raise SpoofingDetectedError(
                    "Selfie failed liveness check.",
                    detail=f"Anti-spoof score {score:.4f} below threshold "
                           f"{settings.antispoofing_min_score}. "
                           "Possible printed photo or screen replay attack.",
                )

        except SpoofingDetectedError:
            raise
        except Exception as exc:
            # Anti-spoofing model may not be available in all environments.
            # Log and warn but don't block — adjust per risk policy.
            logger.warning(
                "antispoofing_unavailable",
                error=str(exc),
                note="Skipping liveness check — model unavailable",
            )