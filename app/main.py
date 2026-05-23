from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.database import Base, engine, ensure_case_analysis_columns
from app.routes import dashboard, pages, prediction, reports
from app.utils import STATIC_DIR, TEMPLATES_DIR, ensure_directories


def create_app() -> FastAPI:
    ensure_directories()
    Base.metadata.create_all(bind=engine)
    ensure_case_analysis_columns()

    fastapi_app = FastAPI(
        title="NeuroScan AI",
        description="AI-assisted brain MRI tumor detection assistant for clinical decision support.",
        version="1.0.0",
    )
    fastapi_app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    fastapi_app.include_router(pages.router)
    fastapi_app.include_router(prediction.router)
    fastapi_app.include_router(dashboard.router)
    fastapi_app.include_router(reports.router)
    return fastapi_app


app = create_app()
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.exception_handler(404)
async def not_found_handler(request: Request, exc):  # noqa: ANN001
    return templates.TemplateResponse(
        request,
        "about.html",
        {
            "request": request,
            "page_title": "Page Not Found",
            "error": "The page you requested could not be found.",
        },
        status_code=404,
    )
