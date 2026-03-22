"""
core/face_comparator.py
────────────────────────
Multi-model face comparison with majority voting.

Strategy:
  1. Run ArcFace + Facenet512 + SFace in parallel-style loop.
  2. Each model votes verified/not based on its tuned threshold.
  3. Pair is verified if ≥ MIN_MODEL_AGREEMENT models agree.
  4. If standard run fails, retry with lower-face masking (facial hair fallback).
"""

from dataclasses import dataclass, field
from tenacity import retry, stop_after_attempt, wait_fixed, retry_if_exception_type
from deepface import DeepFace
from setting import get_settings
from preprocessor import ImagePreprocessor
from logger import get_logger
from exception import VerificationError

settings = get_settings()
logger = get_logger(__name__)
preprocessor = ImagePreprocessor()


@dataclass
class ModelResult:
    model: str
    distance: float
    threshold: float
    verified: bool
    error: str | None = None


@dataclass
class PairResult:
    label: str
    img1_path: str
    img2_path: str
    verified: bool
    avg_distance: float
    model_results: list[ModelResult] = field(default_factory=list)
    used_fallback: bool = False
    agreement: str = ""


class FaceComparator:

    # ── Public API ────────────────────────────────────────────────────────────

    def compare_pair(
        self,
        img1_path: str,
        img2_path: str,
        label: str,
        relaxed: bool = False,
    ) -> PairResult:
        """
        Compare two face images.
        `relaxed=True` raises thresholds (used for age-gap scenarios).
        """
        logger.info("comparing_pair", label=label, relaxed=relaxed)

        model_results = self._run_models(img1_path, img2_path, relaxed=relaxed)
        verified, avg_dist, agreement = self._vote(model_results)

        # If standard run fails → retry with moustache masking
        if not verified:
            logger.info("standard_failed_trying_mask_fallback", label=label)
            m1 = preprocessor.mask_lower_face(img1_path)
            m2 = preprocessor.mask_lower_face(img2_path)
            fallback_results = self._run_models(m1, m2, relaxed=relaxed)
            verified, avg_dist, agreement = self._vote(fallback_results)
            preprocessor.cleanup(m1, m2)
            model_results = fallback_results
            used_fallback = True
        else:
            used_fallback = False

        result = PairResult(
            label=label,
            img1_path=img1_path,
            img2_path=img2_path,
            verified=verified,
            avg_distance=round(avg_dist, 4),
            model_results=model_results,
            used_fallback=used_fallback,
            agreement=agreement,
        )

        logger.info(
            "pair_result",
            label=label,
            verified=verified,
            avg_distance=result.avg_distance,
            agreement=agreement,
            used_fallback=used_fallback,
        )
        return result

    def compare_three_way(
        self,
        aadhaar_path: str,
        pan_path: str,
        selfie_path: str,
        relaxed: bool = False,
    ) -> list[PairResult]:
        """Run all 3 pairs: Aadhaar↔PAN, Aadhaar↔Selfie, PAN↔Selfie."""
        pairs = [
            (aadhaar_path, pan_path,    "Aadhaar ↔ PAN"),
            (aadhaar_path, selfie_path, "Aadhaar ↔ Selfie"),
            (pan_path,     selfie_path, "PAN ↔ Selfie"),
        ]
        return [
            self.compare_pair(img1, img2, label, relaxed=relaxed)
            for img1, img2, label in pairs
        ]

    # ── Private helpers ───────────────────────────────────────────────────────

    def _run_models(
        self,
        img1: str,
        img2: str,
        relaxed: bool = False,
    ) -> list[ModelResult]:
        results: list[ModelResult] = []

        for cfg in settings.model_configs:
            model_name = cfg["name"]
            threshold = cfg["threshold"]
            if relaxed:
                threshold = min(threshold + 0.08, settings.age_gap_threshold)

            try:
                raw = self._verify(img1, img2, model_name)
                dist = raw["distance"]
                verified = dist <= threshold
                results.append(ModelResult(
                    model=model_name,
                    distance=round(dist, 4),
                    threshold=threshold,
                    verified=verified,
                ))
                logger.debug(
                    "model_result",
                    model=model_name,
                    distance=round(dist, 4),
                    threshold=threshold,
                    verified=verified,
                )
            except Exception as exc:
                logger.warning("model_failed", model=model_name, error=str(exc))
                results.append(ModelResult(
                    model=model_name,
                    distance=1.0,
                    threshold=threshold,
                    verified=False,
                    error=str(exc),
                ))

        return results

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_fixed(1),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def _verify(self, img1: str, img2: str, model_name: str) -> dict:
        try:
            return DeepFace.verify(
                img1_path=img1,
                img2_path=img2,
                model_name=model_name,
                detector_backend="retinaface",
                distance_metric="cosine",
                enforce_detection=True,
                align=True,
            )
        except ValueError as exc:
            raise VerificationError(str(exc))

    def _vote(self, results: list[ModelResult]) -> tuple[bool, float, str]:
        valid = [r for r in results if r.error is None]
        if not valid:
            return False, 1.0, "0/0"

        yes_votes = sum(1 for r in valid if r.verified)
        avg_dist = sum(r.distance for r in valid) / len(valid)
        agreement = f"{yes_votes}/{len(valid)}"
        verified = yes_votes >= settings.min_model_agreement

        return verified, avg_dist, agreement