from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.database import get_db
from app.gradcam import GradCAMError, generate_gradcam
from app.ml_model import ModelUnavailableError, PredictionError, model_file_exists, predict_image
from app.models import CaseAnalysis
from app.report_generator import ReportGenerationError, generate_case_report
from app.schemas import PredictionResponse
from app.utils import (
    MODEL_MISSING_MESSAGE,
    TEMPLATES_DIR,
    delete_static_file,
    parse_optional_int,
    read_upload_file,
    sanitize_text,
    save_upload,
)


router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _metadata(
    patient_id,
    patient_name,
    age,
    gender,
    doctor_name,
    scan_type,
    symptoms,
    clinical_history,
    notes,
) -> dict:
    return {
        "patient_id": sanitize_text(patient_id, 80),
        "patient_name": sanitize_text(patient_name, 160),
        "age": parse_optional_int(age),
        "gender": sanitize_text(gender, 40),
        "doctor_name": sanitize_text(doctor_name, 160),
        "scan_type": sanitize_text(scan_type, 120),
        "symptoms": sanitize_text(symptoms, 2000),
        "clinical_history": sanitize_text(clinical_history, 3000),
        "notes": sanitize_text(notes, 3000),
        "doctor_review_status": "Pending Review",
    }


async def _analyze_and_save(
    db: Session,
    file: UploadFile,
    metadata: dict,
) -> tuple[CaseAnalysis, str | None, str | None]:
    content = await read_upload_file(file)
    if not model_file_exists():
        raise ModelUnavailableError(MODEL_MISSING_MESSAGE)

    original_url, disk_path = save_upload(content, file.filename or "scan.png")
    heatmap_url = None
    heatmap_error = None

    try:
        result = predict_image(disk_path)
        try:
            heatmap_url = generate_gradcam(disk_path)
        except GradCAMError as exc:
            heatmap_error = str(exc) or "Heatmap explanation could not be generated for this scan."

        case = CaseAnalysis(
            **metadata,
            original_image_path=original_url,
            heatmap_image_path=heatmap_url,
            prediction_label=str(result["prediction_label"]),
            confidence_score=float(result["confidence_score"]),
            risk_level=str(result["risk_level"]),
        )
        db.add(case)
        db.commit()
        db.refresh(case)
    except (ModelUnavailableError, PredictionError):
        delete_static_file(original_url)
        raise
    except Exception as exc:  # noqa: BLE001
        db.rollback()
        delete_static_file(original_url)
        delete_static_file(heatmap_url)
        raise RuntimeError("The case could not be saved. Please try again.") from exc

    report_url = None
    try:
        generate_case_report(case)
        report_url = f"/report/{case.id}"
    except ReportGenerationError:
        report_url = None

    return case, heatmap_error, report_url


@router.post("/analyze")
async def analyze_scan(
    request: Request,
    file: UploadFile | None = File(default=None),
    patient_id: str | None = Form(default=None),
    patient_name: str | None = Form(default=None),
    age: str | None = Form(default=None),
    gender: str | None = Form(default=None),
    doctor_name: str | None = Form(default=None),
    scan_type: str | None = Form(default=None),
    symptoms: str | None = Form(default=None),
    clinical_history: str | None = Form(default=None),
    notes: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    form_data = {
        "patient_id": patient_id or "",
        "patient_name": patient_name or "",
        "age": age or "",
        "gender": gender or "",
        "doctor_name": doctor_name or "",
        "scan_type": scan_type or "",
        "symptoms": symptoms or "",
        "clinical_history": clinical_history or "",
        "notes": notes or "",
    }
    try:
        case, heatmap_error, _ = await _analyze_and_save(
            db=db,
            file=file,
            metadata=_metadata(
                patient_id,
                patient_name,
                age,
                gender,
                doctor_name,
                scan_type,
                symptoms,
                clinical_history,
                notes,
            ),
        )
    except (ValueError, ModelUnavailableError, PredictionError, RuntimeError) as exc:
        return templates.TemplateResponse(
            request,
            "upload.html",
            {
                "request": request,
                "page_title": "Analyze MRI Scan",
                "error": str(exc),
                "form_data": form_data,
                "model_exists": model_file_exists(),
                "model_missing_message": MODEL_MISSING_MESSAGE,
            },
            status_code=400 if isinstance(exc, ValueError) else 503 if isinstance(exc, ModelUnavailableError) else 500,
        )

    response = RedirectResponse(url=f"/result/{case.id}", status_code=303)
    if heatmap_error:
        response.headers["X-NeuroScan-Heatmap-Warning"] = heatmap_error[:200]
    return response


@router.post("/api/predict", response_model=PredictionResponse)
async def api_predict(
    file: UploadFile = File(...),
    patient_id: str | None = Form(default=None),
    patient_name: str | None = Form(default=None),
    age: str | None = Form(default=None),
    gender: str | None = Form(default=None),
    doctor_name: str | None = Form(default=None),
    scan_type: str | None = Form(default=None),
    symptoms: str | None = Form(default=None),
    clinical_history: str | None = Form(default=None),
    notes: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    try:
        case, _, report_url = await _analyze_and_save(
            db=db,
            file=file,
            metadata=_metadata(
                patient_id,
                patient_name,
                age,
                gender,
                doctor_name,
                scan_type,
                symptoms,
                clinical_history,
                notes,
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except PredictionError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return PredictionResponse(
        case_id=case.id,
        prediction=case.prediction_label,
        confidence=round(case.confidence_score, 4),
        risk_level=case.risk_level,
        original_image_url=case.original_image_path,
        heatmap_url=case.heatmap_image_path,
        report_url=report_url or f"/report/{case.id}",
    )


@router.get("/api/cases")
async def api_cases(db: Session = Depends(get_db)):
    cases = db.query(CaseAnalysis).order_by(CaseAnalysis.created_at.desc()).all()
    return JSONResponse(
        [
            {
                "id": case.id,
                "patient_id": case.patient_id,
                "patient_name": case.patient_name,
                "prediction": case.prediction_label,
                "confidence": round(case.confidence_score, 4),
                "risk_level": case.risk_level,
                "doctor_review_status": case.doctor_review_status or "Pending Review",
                "created_at": case.created_at.isoformat(),
                "detail_url": f"/api/cases/{case.id}",
            }
            for case in cases
        ]
    )


@router.get("/api/cases/{case_id}")
async def api_case_detail(case_id: int, db: Session = Depends(get_db)):
    case = db.query(CaseAnalysis).filter(CaseAnalysis.id == case_id).first()
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found.")
    return {
        "id": case.id,
        "patient_id": case.patient_id,
        "patient_name": case.patient_name,
        "age": case.age,
        "gender": case.gender,
        "doctor_name": case.doctor_name,
        "scan_type": case.scan_type,
        "symptoms": case.symptoms,
        "clinical_history": case.clinical_history,
        "notes": case.notes,
        "prediction": case.prediction_label,
        "confidence": round(case.confidence_score, 4),
        "risk_level": case.risk_level,
        "doctor_review_status": case.doctor_review_status or "Pending Review",
        "doctor_final_assessment": case.doctor_final_assessment,
        "follow_up_recommendation": case.follow_up_recommendation,
        "created_at": case.created_at.isoformat(),
        "original_image_url": case.original_image_path,
        "heatmap_url": case.heatmap_image_path,
        "report_url": f"/report/{case.id}",
    }
