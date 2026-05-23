from datetime import datetime

from sqlalchemy import Column, DateTime, Float, Integer, String, Text

from app.database import Base


class CaseAnalysis(Base):
    """Saved AI-assisted analysis for a single uploaded MRI image."""

    __tablename__ = "case_analyses"

    id = Column(Integer, primary_key=True, index=True)
    patient_id = Column(String(80), nullable=True, index=True)
    patient_name = Column(String(160), nullable=True, index=True)
    age = Column(Integer, nullable=True)
    gender = Column(String(40), nullable=True)
    doctor_name = Column(String(160), nullable=True)
    scan_type = Column(String(120), nullable=True)
    symptoms = Column(Text, nullable=True)
    clinical_history = Column(Text, nullable=True)
    notes = Column(Text, nullable=True)
    original_image_path = Column(String(500), nullable=False)
    heatmap_image_path = Column(String(500), nullable=True)
    prediction_label = Column(String(120), nullable=False, index=True)
    confidence_score = Column(Float, nullable=False)
    risk_level = Column(String(80), nullable=False, index=True)
    doctor_review_status = Column(String(80), default="Pending Review", nullable=True, index=True)
    doctor_final_assessment = Column(Text, nullable=True)
    follow_up_recommendation = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
