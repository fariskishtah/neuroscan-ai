from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import CaseAnalysis
from app.report_generator import (
    REPORT_DISCLAIMER,
    ReportGenerationError,
    clinical_interpretation_for_case,
    generate_case_report,
    load_model_metrics,
    recommended_steps_for_case,
)
from app.utils import TEMPLATES_DIR


router = APIRouter()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _case_or_404(case_id: int, db: Session) -> CaseAnalysis:
    case = db.query(CaseAnalysis).filter(CaseAnalysis.id == case_id).first()
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found.")
    return case


@router.get("/report/{case_id}")
async def download_report(case_id: int, db: Session = Depends(get_db)):
    case = _case_or_404(case_id, db)
    try:
        report_path = generate_case_report(case)
    except ReportGenerationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    path = Path(report_path)
    if not path.exists():
        raise HTTPException(status_code=500, detail="The PDF report could not be found after generation.")
    return FileResponse(
        path=str(path),
        media_type="application/pdf",
        filename=f"NeuroScanAI_Case_{case.id}_Report.pdf",
    )


@router.get("/report/{case_id}/preview", response_class=HTMLResponse)
async def preview_report(case_id: int, request: Request, db: Session = Depends(get_db)):
    case = _case_or_404(case_id, db)
    return templates.TemplateResponse(
        request,
        "report_preview.html",
        {
            "request": request,
            "page_title": f"Report Preview Case #{case.id}",
            "case": case,
            "interpretation": clinical_interpretation_for_case(case),
            "recommended_steps": recommended_steps_for_case(case),
            "metrics": load_model_metrics(),
            "disclaimer": REPORT_DISCLAIMER,
            "report_url": f"/report/{case.id}",
        },
    )


@router.get("/reports/{case_id}/download")
async def legacy_download_report(case_id: int):
    return RedirectResponse(url=f"/report/{case_id}", status_code=303)
