from __future__ import annotations

import json
from collections import Counter

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import CaseAnalysis
from app.utils import TEMPLATES_DIR


router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@router.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page(request: Request, db: Session = Depends(get_db)):
    cases = db.query(CaseAnalysis).order_by(CaseAnalysis.created_at.desc()).all()
    total = len(cases)
    tumor_cases = [case for case in cases if "Possible Tumor" in case.prediction_label]
    no_tumor_cases = [case for case in cases if "No Tumor" in case.prediction_label]
    high_suspicion = [case for case in cases if case.risk_level == "High AI suspicion"]
    pending_review = [case for case in cases if (case.doctor_review_status or "Pending Review") == "Pending Review"]
    reviewed_cases = [case for case in cases if (case.doctor_review_status or "") == "Reviewed"]
    avg_confidence = sum(case.confidence_score for case in cases) / total if total else 0.0

    by_day = Counter(case.created_at.strftime("%Y-%m-%d") for case in cases)
    line_labels = sorted(by_day.keys())
    line_values = [by_day[label] for label in line_labels]
    risk_counts = Counter(case.risk_level for case in cases)
    review_counts = Counter(case.doctor_review_status or "Pending Review" for case in cases)

    chart_data = {
        "tumorPie": {
            "labels": ["Possible tumor pattern", "No tumor pattern"],
            "values": [len(tumor_cases), len(no_tumor_cases)],
        },
        "riskPie": {
            "labels": ["Low AI suspicion", "Moderate AI suspicion", "High AI suspicion"],
            "values": [
                risk_counts.get("Low AI suspicion", 0),
                risk_counts.get("Moderate AI suspicion", 0),
                risk_counts.get("High AI suspicion", 0),
            ],
        },
        "reviewPie": {
            "labels": ["Pending Review", "Reviewed", "Needs Follow-up", "Archived"],
            "values": [
                review_counts.get("Pending Review", 0),
                review_counts.get("Reviewed", 0),
                review_counts.get("Needs Follow-up", 0),
                review_counts.get("Archived", 0),
            ],
        },
        "casesLine": {
            "labels": line_labels,
            "values": line_values,
        },
    }

    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {
            "request": request,
            "page_title": "Clinical Dashboard",
            "total": total,
            "tumor_count": len(tumor_cases),
            "no_tumor_count": len(no_tumor_cases),
            "average_confidence": avg_confidence,
            "high_suspicion_count": len(high_suspicion),
            "pending_review_count": len(pending_review),
            "reviewed_count": len(reviewed_cases),
            "recent_cases": cases[:6],
            "chart_data": json.dumps(chart_data),
        },
    )
