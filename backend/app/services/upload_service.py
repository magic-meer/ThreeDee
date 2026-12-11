"""Upload service."""

from __future__ import annotations

from typing import Any


class UploadService:
    async def upload_file(self, dataset_id: str, file_data: bytes, filename: str) -> dict[str, Any]:
        """Store an uploaded file. Real implementation writes to storage/."""
        return {
            "dataset_id": dataset_id,
            "filename": filename,
            "size_bytes": len(file_data),
            "status": "stored",
        }
