"""Configuration shared by the server, CLI imports and tests."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
VERSION = "1.0.0"


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("VERIPIXEL_DATA_DIR", ROOT / "data")).resolve())
    max_bytes: int = field(default_factory=lambda: int(os.getenv("VERIPIXEL_MAX_BYTES", 16 * 1024 * 1024)))
    max_pixels: int = field(default_factory=lambda: int(os.getenv("VERIPIXEL_MAX_PIXELS", 4_000_000)))
    max_side: int = field(default_factory=lambda: int(os.getenv("VERIPIXEL_MAX_SIDE", 4096)))
    origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173",
                               "http://localhost:8000", "http://127.0.0.1:8000")

    def __post_init__(self):
        if min(self.max_bytes, self.max_pixels, self.max_side) < 1:
            raise ValueError("Image limits must be positive.")
