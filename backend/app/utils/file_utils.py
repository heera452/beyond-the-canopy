"""File validation, size limits, and safe UUID-based storage helpers."""
from __future__ import annotations

import hashlib
import os
import re
import uuid
from pathlib import Path
from typing import Tuple

from fastapi import HTTPException, UploadFile

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
UPLOAD_ROOT = BASE_DIR / os.getenv("UPLOAD_DIR", "backend/uploads")
AUDIO_DIR = UPLOAD_ROOT / "audio"
IMAGE_DIR = UPLOAD_ROOT / "images"

AUDIO_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

MAX_AUDIO_BYTES = int(os.getenv("MAX_AUDIO_SIZE_MB", "25")) * 1024 * 1024
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_SIZE_MB", "15")) * 1024 * 1024


def sanitize_filename(filename: str) -> str:
    """Strip directory traversal chars and keep a clean readable filename."""
    base = Path(filename or "upload").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return cleaned[:120] or "upload"


def compute_bytes_sha256(content: bytes) -> str:
    """Compute SHA-256 hex digest for uploaded file bytes."""
    return hashlib.sha256(content).hexdigest()


async def read_and_validate_upload(upload: UploadFile, kind: str) -> Tuple[bytes, str, str, str]:
    """Validate file extension/size and return (content, ext, safe_original_name, sha256_hex)
    without writing to disk (allows duplicate checks before storing files).
    """
    if kind == "audio":
        allowed = ALLOWED_AUDIO_EXTENSIONS
        max_bytes = MAX_AUDIO_BYTES
    elif kind == "image":
        allowed = ALLOWED_IMAGE_EXTENSIONS
        max_bytes = MAX_IMAGE_BYTES
    else:
        raise HTTPException(status_code=400, detail="Unsupported upload kind.")

    original_name = sanitize_filename(upload.filename or f"{kind}_file")
    ext = Path(original_name).suffix.lower()
    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported {kind} format '{ext or 'none'}'. Allowed: {', '.join(sorted(allowed))}.",
        )

    content = await upload.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > max_bytes:
        mb_limit = max_bytes // (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {mb_limit} MB for {kind} uploads.",
        )

    return content, ext, original_name, compute_bytes_sha256(content)


def persist_upload_bytes(content: bytes, ext: str, kind: str) -> Tuple[Path, str]:
    """Write validated upload bytes under a safe UUID filename inside UPLOAD_ROOT."""
    if kind == "audio":
        dest_dir = AUDIO_DIR
        url_prefix = "/uploads/audio"
    elif kind == "image":
        dest_dir = IMAGE_DIR
        url_prefix = "/uploads/images"
    else:
        raise HTTPException(status_code=400, detail="Unsupported upload kind.")

    safe_name = f"{uuid.uuid4().hex}{ext}"
    dest_path = (dest_dir / safe_name).resolve()

    # Defense-in-depth: guarantee resolved target stays inside upload directory
    if dest_dir.resolve() not in dest_path.parents:
        raise HTTPException(status_code=400, detail="Invalid upload path detected.")

    with open(dest_path, "wb") as f:
        f.write(content)

    return dest_path, f"{url_prefix}/{safe_name}"


async def save_validated_upload(upload: UploadFile, kind: str) -> Tuple[Path, str, str]:
    """Validate file extension and size, persist under a safe UUID filename.

    Returns (absolute_path, relative_url_path, safe_original_filename).
    """
    content, ext, original_name, _sha = await read_and_validate_upload(upload, kind=kind)
    dest_path, relative_url = persist_upload_bytes(content, ext, kind=kind)
    return dest_path, relative_url, original_name


def safe_delete_upload(file_path: str) -> None:
    """Safely remove an uploaded file only if it resides inside UPLOAD_ROOT."""
    if not file_path:
        return
    try:
        target = Path(file_path).resolve()
        if UPLOAD_ROOT.resolve() in target.parents and target.is_file():
            target.unlink(missing_ok=True)
    except Exception:
        pass

