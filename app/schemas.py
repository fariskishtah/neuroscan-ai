from datetime import datetime
from typing import Optional

from pydantic import BaseModel

try:
    from pydantic import ConfigDict
except ImportError:  # Pydantic v1 fallback
    ConfigDict = None


class CaseBase(BaseModel):
    patient_id: Optional[str] = None
    patient_name: Optional[str] = None
    age: Optional[int] = None
    gender: Optional[str] = None
    doctor_name: Optional[str] = None
    scan_type: Optional[str] = None
    symptoms: Optional[str] = None
    clinical_history: Optional[str] = None
    notes: Optional[str] = None


class CaseRead(CaseBase):
    id: int
    original_image_path: str
    heatmap_image_path: Optional[str] = None
    prediction_label: str
    confidence_score: float
    risk_level: str
    doctor_review_status: Optional[str] = None
    doctor_final_assessment: Optional[str] = None
    follow_up_recommendation: Optional[str] = None
    created_at: datetime

    if ConfigDict is not None:
        model_config = ConfigDict(from_attributes=True)
    else:
        class Config:
            orm_mode = True


class PredictionResponse(BaseModel):
    case_id: int
    prediction: str
    confidence: float
    risk_level: str
    original_image_url: str
    heatmap_url: Optional[str] = None
    report_url: Optional[str] = None
