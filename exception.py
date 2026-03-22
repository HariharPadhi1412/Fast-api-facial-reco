class KYCBaseException(Exception):
    """Root exception for all KYC errors."""
    http_status: int = 500
    error_code: str = "KYC_ERROR"

    def __init__(self, message: str, detail: str | None = None):
        super().__init__(message)
        self.message = message
        self.detail = detail or message


class ImageValidationError(KYCBaseException):
    """Raised when an uploaded image fails validation checks."""
    http_status = 422
    error_code = "IMAGE_VALIDATION_ERROR"


class FaceNotDetectedError(KYCBaseException):
    """Raised when no face is found in an image."""
    http_status = 422
    error_code = "FACE_NOT_DETECTED"


class MultipleFacesError(KYCBaseException):
    """Raised when more than one face is found in an image."""
    http_status = 422
    error_code = "MULTIPLE_FACES_DETECTED"


class SpoofingDetectedError(KYCBaseException):
    """Raised when the selfie fails liveness / anti-spoofing check."""
    http_status = 403
    error_code = "SPOOFING_DETECTED"


class VerificationError(KYCBaseException):
    """Raised when the verification pipeline encounters an internal error."""
    http_status = 500
    error_code = "VERIFICATION_ERROR"


class FileSizeLimitError(KYCBaseException):
    """Raised when uploaded file exceeds size limit."""
    http_status = 413
    error_code = "FILE_TOO_LARGE"


class UnsupportedFileTypeError(KYCBaseException):
    """Raised when file extension is not allowed."""
    http_status = 415
    error_code = "UNSUPPORTED_FILE_TYPE"