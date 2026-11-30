"""Configuration shared by the server, CLI imports and tests."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
VERSION = "1.0.0"

LOCAL_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173",
                 "http://localhost:8000", "http://127.0.0.1:8000")


def allowed_origins() -> tuple[str, ...]:
    deployed = os.getenv("VERIPIXEL_ORIGINS", "")
    return LOCAL_ORIGINS + tuple(origin.strip().rstrip("/") for origin in deployed.split(",") if origin.strip())


def image_byte_limit() -> int:
    default = 4 * 1024 * 1024 if os.getenv("VERCEL") == "1" else 16 * 1024 * 1024
    return int(os.getenv("VERIPIXEL_MAX_BYTES", default))


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("VERIPIXEL_DATA_DIR", ROOT / "data")).resolve())
    max_bytes: int = field(default_factory=image_byte_limit)
    max_pixels: int = field(default_factory=lambda: int(os.getenv("VERIPIXEL_MAX_PIXELS", 4_000_000)))
    max_side: int = field(default_factory=lambda: int(os.getenv("VERIPIXEL_MAX_SIDE", 4096)))
    origins: tuple[str, ...] = field(default_factory=allowed_origins)
    access_password: str = field(default_factory=lambda: os.getenv("VERIPIXEL_ACCESS_PASSWORD", ""), repr=False)
    require_auth: bool = field(default_factory=lambda: os.getenv("VERIPIXEL_REQUIRE_AUTH") == "1")
    serverless: bool = field(default_factory=lambda: os.getenv("VERCEL") == "1")
    blob_configured: bool = field(default_factory=lambda: bool(
        os.getenv("BLOB_READ_WRITE_TOKEN") or os.getenv("BLOB_STORE_ID")))

    def __post_init__(self):
        if min(self.max_bytes, self.max_pixels, self.max_side) < 1:
            raise ValueError("Image limits must be positive.")
        if self.require_auth and not self.access_password:
            raise ValueError("Set VERIPIXEL_ACCESS_PASSWORD for hosted access.")
