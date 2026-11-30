from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Detector(BaseModel):
    model_config = ConfigDict(extra="allow")
    score: float | None = Field(ge=0, le=1)
    applicable: bool
    explanation: str
    features: dict[str, Any]
    parameters: dict[str, Any]
    elapsed_ms: float


class Fusion(BaseModel):
    model_config = ConfigDict(extra="allow")
    score: float | None = Field(ge=0, le=1)
    coverage: float = Field(ge=0, le=1)
    status: str
    weights: dict[str, float]
    explanation: str


class Analysis(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    filename: str
    sha256: str
    created_at: str
    width: int
    height: int
    image_format: str
    elapsed_ms: float
    original_url: str
    preview_url: str
    maps: dict[str, str]
    detectors: dict[str, Detector]
    fusion: Fusion
    histogram: list[int]
    versions: dict[str, Any]
    metadata: dict[str, Any]


class HistoryEntry(BaseModel):
    id: str
    filename: str
    created_at: str
    score: float | None
    status: str
    width: int
    height: int
    elapsed_ms: float
    thumbnail_url: str


class SimulationResult(BaseModel):
    analysis: Analysis
    before_url: str
    truth_url: str
    comparison_url: str
    metrics: dict[str, float | None]
    parameters: dict[str, Any]
    family_id: str


class BenchmarkRequest(BaseModel):
    profile: Literal["quick", "full"] = "quick"
    seed: int = Field(default=42, ge=0, le=2**31-1)
    train_models: bool = False


class Job(BaseModel):
    id: str
    status: Literal["queued", "running", "completed", "failed"]
    progress: float
    message: str
    result: dict[str, Any] | None = None
    downloads: dict[str, str] = Field(default_factory=dict)
