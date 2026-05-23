from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Optional
from uuid import uuid4

from PIL import Image, UnidentifiedImageError
from starlette.datastructures import UploadFile


APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
STATIC_DIR = APP_DIR / "static"
TEMPLATES_DIR = APP_DIR / "templates"
UPLOAD_DIR = STATIC_DIR / "uploads"
HEATMAP_DIR = STATIC_DIR / "heatmaps"
REPORT_DIR = STATIC_DIR / "reports"
ASSETS_DIR = STATIC_DIR / "assets"
SAVED_MODEL_DIR = APP_DIR / "saved_model"
MODEL_PATH = SAVED_MODEL_DIR / "brain_tumor_model.h5"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024
MODEL_MISSING_MESSAGE = "Model file not found. Please train the model first using python train_model.py."


def ensure_directories() -> None:
    """Create controlled storage folders used by the application."""
    for folder in [UPLOAD_DIR, HEATMAP_DIR, REPORT_DIR, ASSETS_DIR, SAVED_MODEL_DIR]:
        folder.mkdir(parents=True, exist_ok=True)


def sanitize_text(value: Optional[str], max_length: int = 250) -> Optional[str]:
    """Keep user-entered metadata short and display-safe."""
    if value is None:
        return None
    cleaned = " ".join(value.strip().split())
    if not cleaned:
        return None
    return cleaned[:max_length]


def parse_optional_int(value: Optional[str]) -> Optional[int]:
    if value is None or str(value).strip() == "":
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    if parsed < 0 or parsed > 130:
        return None
    return parsed


def allowed_file(filename: str) -> bool:
    return Path(filename or "").suffix.lower() in ALLOWED_EXTENSIONS


async def read_upload_file(file: UploadFile) -> bytes:
    """Read and validate an uploaded file without exposing local paths."""
    if file is None or not file.filename:
        raise ValueError("Please choose an MRI image to upload.")

    if not allowed_file(file.filename):
        raise ValueError("Unsupported file type. Please upload a JPG, JPEG, or PNG image.")

    content = await file.read()
    if not content:
        raise ValueError("The uploaded file is empty. Please choose a valid MRI image.")

    if len(content) > MAX_UPLOAD_SIZE_BYTES:
        raise ValueError("File is too large. Maximum allowed size is 10 MB.")

    return content


def validate_image_bytes(content: bytes) -> Image.Image:
    """Validate image bytes and return a normalized RGB Pillow image."""
    try:
        with Image.open(BytesIO(content)) as image:
            image.verify()
        with Image.open(BytesIO(content)) as image:
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("Invalid or corrupted image. Please upload a readable MRI image.") from exc


def save_upload(content: bytes, original_filename: str) -> tuple[str, Path]:
    """Save an uploaded image into the controlled static uploads folder."""
    ensure_directories()
    image = validate_image_bytes(content)
    original_ext = Path(original_filename).suffix.lower()
    ext = ".jpg" if original_ext in {".jpg", ".jpeg"} else ".png"
    filename = f"scan_{uuid4().hex}{ext}"
    disk_path = UPLOAD_DIR / filename
    image.save(disk_path, format="JPEG" if ext == ".jpg" else "PNG", quality=94)
    return f"/static/uploads/{filename}", disk_path


def static_url_to_path(url: Optional[str]) -> Optional[Path]:
    """Convert a stored /static URL into a local path inside app/static."""
    if not url or not url.startswith("/static/"):
        return None
    relative = url.removeprefix("/static/").lstrip("/")
    path = (STATIC_DIR / relative).resolve()
    try:
        path.relative_to(STATIC_DIR.resolve())
    except ValueError:
        return None
    return path


def delete_static_file(url: Optional[str]) -> None:
    path = static_url_to_path(url)
    if path and path.exists() and path.is_file():
        path.unlink(missing_ok=True)


def confidence_percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def report_url_for_case(case_id: int) -> str:
    return f"/static/reports/case_{case_id}_neuroscan_report.pdf"
