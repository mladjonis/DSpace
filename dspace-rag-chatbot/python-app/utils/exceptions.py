from __future__ import annotations
from typing import List, Optional


class RAGError(Exception):
    code: str = "rag_error"
    http_status: int = 500

    def __init__(self, message: str, *, code: Optional[str] = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code

    def to_dict(self) -> dict:
        return {"success": False, "error": str(self), "error_code": self.code}

class ValidationError(RAGError):
    code = "validation_error"
    http_status = 400

    def __init__(self, message: str, *, details: Optional[List[dict]] = None) -> None:
        super().__init__(message)
        self.details = details or []

    def to_dict(self) -> dict:
        body = super().to_dict()
        if self.details:
            body["details"] = self.details
        return body
