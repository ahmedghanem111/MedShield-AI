from datetime import datetime

from pydantic import BaseModel, Field


class AuditHistoryItem(BaseModel):
    audit_id: int
    original_filename: str
    status: str
    files_count: int
    created_at: datetime
    overall_is_fake: bool | None = None
    overall_has_tumor: bool | None = None
    slices_count: int | None = None


class AuditHistoryResponse(BaseModel):
    items: list[AuditHistoryItem]
    total: int
    limit: int
    offset: int


class SliceResult(BaseModel):
    index: int
    name: str
    source_filename: str
    slice_index: int | None = None
    prob_tumor: float
    prob_fake: float
    has_tumor: bool
    is_fake: bool
    mask_pixels: int
    heatmap_mean: float
    bboxes: list[list[int]] = Field(default_factory=list)
    reason: str
    decision: str
    tumor_type: str | None = None
    tumor_type_label: str | None = None
    tumor_type_confidence: float | None = None
    tumor_type_probabilities: dict[str, float] | None = None
    diagnosis_withheld: bool = False
    authenticity_score: float | None = None


class AuditSummary(BaseModel):
    slices_count: int
    fake_count: int
    tumor_count: int
    overall_is_fake: bool
    overall_has_tumor: bool
    overall_decision: str
    model_name: str
    mean_fake_probability: float
    mean_tumor_probability: float
    diagnosis_withheld: bool = False


class AuditDetailResponse(BaseModel):
    audit_id: int
    status: str
    files_count: int
    original_filename: str
    created_at: datetime
    error_message: str | None = None
    summary: AuditSummary | None = None
    slices: list[SliceResult] = Field(default_factory=list)
