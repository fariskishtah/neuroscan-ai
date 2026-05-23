from __future__ import annotations

import json
import csv
from io import StringIO
from pathlib import Path

from fastapi import APIRouter, Depends, Form, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.database import get_db
from app.ml_model import model_file_exists
from app.models import CaseAnalysis
from app.utils import (
    ASSETS_DIR,
    MODEL_MISSING_MESSAGE,
    TEMPLATES_DIR,
    delete_static_file,
    report_url_for_case,
    sanitize_text,
)


router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
REVIEW_STATUSES = ["Pending Review", "Reviewed", "Needs Follow-up", "Archived"]


def _case_or_404(case_id: int, db: Session) -> CaseAnalysis | None:
    return db.query(CaseAnalysis).filter(CaseAnalysis.id == case_id).first()


@router.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "request": request,
            "page_title": "AI-Assisted Brain MRI Tumor Detection",
        },
    )


@router.get("/upload", response_class=HTMLResponse)
async def upload_page(request: Request):
    return templates.TemplateResponse(
        request,
        "upload.html",
        {
            "request": request,
            "page_title": "Analyze MRI Scan",
            "model_exists": model_file_exists(),
            "model_missing_message": MODEL_MISSING_MESSAGE,
        },
    )


@router.get("/result/{case_id}", response_class=HTMLResponse)
async def result_page(case_id: int, request: Request, db: Session = Depends(get_db)):
    case = _case_or_404(case_id, db)
    if case is None:
        return templates.TemplateResponse(
            request,
            "about.html",
            {"request": request, "page_title": "Case Not Found", "error": "This case could not be found."},
            status_code=404,
        )
    return templates.TemplateResponse(
        request,
        "result.html",
        {
            "request": request,
            "page_title": f"Case #{case.id} Result",
            "case": case,
            "report_url": f"/report/{case.id}",
            "report_preview_url": f"/report/{case.id}/preview",
            "heatmap_missing": not case.heatmap_image_path,
        },
    )


@router.get("/history", response_class=HTMLResponse)
async def history_page(
    request: Request,
    search: str | None = Query(default=None),
    prediction: str = Query(default="all"),
    risk_level: str = Query(default="all"),
    review_status: str = Query(default="all"),
    db: Session = Depends(get_db),
):
    query = db.query(CaseAnalysis)
    if search:
        token = f"%{search.strip()}%"
        query = query.filter(or_(CaseAnalysis.patient_name.ilike(token), CaseAnalysis.patient_id.ilike(token)))
    if prediction == "tumor":
        query = query.filter(CaseAnalysis.prediction_label.ilike("%Possible Tumor%"))
    elif prediction == "no_tumor":
        query = query.filter(CaseAnalysis.prediction_label.ilike("%No Tumor%"))
    if risk_level != "all":
        query = query.filter(CaseAnalysis.risk_level == risk_level)
    if review_status != "all":
        query = query.filter(CaseAnalysis.doctor_review_status == review_status)

    cases = query.order_by(CaseAnalysis.created_at.desc()).all()
    return templates.TemplateResponse(
        request,
        "history.html",
        {
            "request": request,
            "page_title": "Case History",
            "cases": cases,
            "search": search or "",
            "prediction": prediction,
            "risk_level": risk_level,
            "review_status": review_status,
            "review_statuses": REVIEW_STATUSES,
            "risk_levels": ["Low AI suspicion", "Moderate AI suspicion", "High AI suspicion"],
        },
    )


@router.get("/cases/export.csv")
async def export_cases_csv(db: Session = Depends(get_db)):
    cases = db.query(CaseAnalysis).order_by(CaseAnalysis.created_at.desc()).all()
    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "case_id",
            "patient_id",
            "patient_name",
            "age",
            "gender",
            "doctor_name",
            "scan_type",
            "prediction_label",
            "confidence_score",
            "risk_level",
            "doctor_review_status",
            "doctor_final_assessment",
            "follow_up_recommendation",
            "created_at",
        ]
    )
    for case in cases:
        writer.writerow(
            [
                case.id,
                case.patient_id or "",
                case.patient_name or "",
                case.age or "",
                case.gender or "",
                case.doctor_name or "",
                case.scan_type or "",
                case.prediction_label,
                f"{case.confidence_score:.4f}",
                case.risk_level,
                case.doctor_review_status or "Pending Review",
                case.doctor_final_assessment or "",
                case.follow_up_recommendation or "",
                case.created_at.isoformat(),
            ]
        )
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=neuroscan_cases_export.csv"},
    )


@router.get("/cases/{case_id}", response_class=HTMLResponse)
async def case_detail_page(case_id: int, request: Request, db: Session = Depends(get_db)):
    case = _case_or_404(case_id, db)
    if case is None:
        return templates.TemplateResponse(
            request,
            "about.html",
            {"request": request, "page_title": "Case Not Found", "error": "This case could not be found."},
            status_code=404,
        )
    return templates.TemplateResponse(
        request,
        "case_detail.html",
        {
            "request": request,
            "page_title": f"Case #{case.id}",
            "case": case,
            "report_url": f"/report/{case.id}",
            "report_preview_url": f"/report/{case.id}/preview",
            "review_statuses": REVIEW_STATUSES,
        },
    )


@router.post("/case/{case_id}/review")
async def update_case_review(
    case_id: int,
    doctor_review_status: str = Form(default="Pending Review"),
    doctor_final_assessment: str | None = Form(default=None),
    follow_up_recommendation: str | None = Form(default=None),
    notes: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    case = _case_or_404(case_id, db)
    if case is None:
        return RedirectResponse(url="/history", status_code=303)

    status = sanitize_text(doctor_review_status, 80) or "Pending Review"
    case.doctor_review_status = status if status in REVIEW_STATUSES else "Pending Review"
    case.doctor_final_assessment = sanitize_text(doctor_final_assessment, 3000)
    case.follow_up_recommendation = sanitize_text(follow_up_recommendation, 2000)
    case.notes = sanitize_text(notes, 3000)
    db.commit()
    return RedirectResponse(url=f"/cases/{case.id}", status_code=303)


@router.post("/cases/{case_id}/delete")
async def delete_case(case_id: int, db: Session = Depends(get_db)):
    case = _case_or_404(case_id, db)
    if case is not None:
        delete_static_file(case.original_image_path)
        delete_static_file(case.heatmap_image_path)
        delete_static_file(report_url_for_case(case.id))
        db.delete(case)
        db.commit()
    return RedirectResponse(url="/history", status_code=303)


@router.get("/model-performance", response_class=HTMLResponse)
async def model_performance_page(request: Request):
    metrics_path = ASSETS_DIR / "model_metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        metrics = {
            "status": "not_evaluated",
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1_score": None,
            "message": "Model metrics are not available yet. Run python evaluate_model.py after training.",
        }

    asset_flags = {
        "confusion_matrix": Path(ASSETS_DIR / "confusion_matrix.png").exists(),
        "roc_curve": Path(ASSETS_DIR / "roc_curve.png").exists(),
        "training_accuracy": Path(ASSETS_DIR / "training_accuracy.png").exists(),
        "training_loss": Path(ASSETS_DIR / "training_loss.png").exists(),
    }
    return templates.TemplateResponse(
        request,
        "model_performance.html",
        {
            "request": request,
            "page_title": "Model Performance",
            "metrics": metrics,
            "asset_flags": asset_flags,
        },
    )


@router.get("/about", response_class=HTMLResponse)
async def about_page(request: Request):
    return templates.TemplateResponse(
        request,
        "about.html",
        {
            "request": request,
            "page_title": "About NeuroScan AI",
        },
    )
