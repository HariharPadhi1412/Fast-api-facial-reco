"""
core/preprocessor.py
─────────────────────
Image preprocessing pipeline that normalises ID card photos and selfies
before they are passed to face-recognition models.

Handles:
  • Upscaling low-res ID card photos
  • CLAHE lighting normalisation
  • Sharpening / contrast boost
  • Lower-face masking (moustache / beard compensation)
  • Glare removal for laminated cards
"""

import os
import uuid
import cv2
import numpy as np
from pathlib import Path

from setting import get_settings
from logger import get_logger
from exception import ImageValidationError

settings = get_settings()
logger = get_logger(__name__)


class ImagePreprocessor:
    """Stateless image preprocessing — every method returns a file path."""

    def __init__(self, temp_dir: str | None = None):
        self.temp_dir = Path(temp_dir or settings.temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    # ── Public API ────────────────────────────────────────────────────────────

    def preprocess_id_photo(self, image_path: str) -> str:
        """Full preprocessing pipeline for Aadhaar / PAN card photos."""
        logger.info("preprocessing_id_photo", path=image_path)
        img = self._load(image_path)
        img = self._remove_glare(img)
        img = self._upscale(img)
        img = self._normalize_lighting(img)
        img = self._sharpen(img)
        return self._save(img, prefix="id")

    def preprocess_selfie(self, image_path: str) -> str:
        """Preprocessing pipeline for live selfie photos."""
        logger.info("preprocessing_selfie", path=image_path)
        img = self._load(image_path)
        img = self._normalize_lighting(img)
        return self._save(img, prefix="selfie")

    def mask_lower_face(self, image_path: str, mask_fraction: float = 0.38) -> str:
        """
        Blacks out the lower `mask_fraction` of every detected face.
        Used as fallback when facial hair causes false negatives.
        """
        logger.info("masking_lower_face", path=image_path, fraction=mask_fraction)
        img = self._load(image_path)
        

        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml" # type: ignore
        ) 
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        if len(faces) == 0:
            logger.warning("no_face_for_masking", path=image_path)
            return image_path  # Return original — masking not possible

        for x, y, w, h in faces:
            mask_start_y = y + int(h * (1 - mask_fraction))
            img[mask_start_y: y + h, x: x + w] = 0

        return self._save(img, prefix="masked")

    def cleanup(self, *paths: str) -> None:
        """Remove temporary files created during preprocessing."""
        for path in paths:
            try:
                if path and os.path.exists(path) and str(self.temp_dir) in path:
                    os.remove(path)
            except OSError as e:
                logger.warning("cleanup_failed", path=path, error=str(e))

    # ── Private helpers ───────────────────────────────────────────────────────

    def _load(self, path: str) -> np.ndarray:
        img = cv2.imread(path)
        if img is None:
            raise ImageValidationError(f"Cannot read image: {path}")
        return img

    def _save(self, img: np.ndarray, prefix: str = "proc") -> str:
        filename = f"{prefix}_{uuid.uuid4().hex[:8]}.jpg"
        out_path = str(self.temp_dir / filename)
        cv2.imwrite(out_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return out_path

    def _upscale(self, img: np.ndarray) -> np.ndarray:
        if settings.upscale_factor <= 1:
            return img
        return cv2.resize(
            img, None,
            fx=settings.upscale_factor,
            fy=settings.upscale_factor,
            interpolation=cv2.INTER_CUBIC,
        )

    def _normalize_lighting(self, img: np.ndarray) -> np.ndarray:
        if not settings.normalize_lighting:
            return img
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=settings.clahe_clip_limit,
            tileGridSize=(8, 8),
        )
        l_ch = clahe.apply(l_ch)
        enhanced = cv2.merge((l_ch, a_ch, b_ch))
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    def _sharpen(self, img: np.ndarray) -> np.ndarray:
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        return cv2.filter2D(img, -1, kernel)

    def _remove_glare(self, img: np.ndarray) -> np.ndarray:
        """Reduce specular highlights common on laminated ID cards."""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        _, s_ch, v_ch = cv2.split(hsv)
        # Glare pixels: very high V, very low S
        glare_mask = (v_ch > 240) & (s_ch < 30)
        glare_mask = glare_mask.astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        glare_mask = cv2.dilate(glare_mask, kernel, iterations=1)
        return cv2.inpaint(img, glare_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)