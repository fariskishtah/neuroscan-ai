from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "dataset" / "raw"
MODEL_PATH = PROJECT_DIR / "app" / "saved_model" / "brain_tumor_model.h5"

REQUIRED_IMPORTS = {
    "fastapi": "fastapi",
    "tensorflow": "tensorflow",
    "numpy": "numpy",
    "PIL": "pillow",
    "cv2": "opencv-python",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
    "sqlalchemy": "sqlalchemy",
    "reportlab": "reportlab",
}


def check_python_version() -> bool:
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    if version >= (3, 13):
        print("TensorFlow may not support Python 3.13+ yet. Please use Python 3.11 for this project.")
        return False
    if version[:2] != (3, 11):
        print("Warning: Python 3.11 is recommended for best TensorFlow compatibility.")
    return True


def check_required_libraries() -> bool:
    missing = []
    for import_name, package_name in REQUIRED_IMPORTS.items():
        if importlib.util.find_spec(import_name) is None:
            missing.append(package_name)
    if missing:
        print("Missing required libraries: " + ", ".join(missing))
        print("Run: pip install -r requirements.txt")
        return False
    return True


def raw_dataset_has_files() -> bool:
    return RAW_DIR.exists() and any(path.is_file() and path.name != ".gitkeep" for path in RAW_DIR.rglob("*"))


def run_step(script_name: str) -> bool:
    print(f"\nRunning {script_name}")
    print("-" * (8 + len(script_name)))
    result = subprocess.run([sys.executable, script_name], cwd=PROJECT_DIR, check=False)
    if result.returncode != 0:
        print(f"{script_name} failed with exit code {result.returncode}.")
        return False
    return True


def main() -> int:
    print("NeuroScan AI one-click AI pipeline")
    print("----------------------------------")

    if not check_python_version():
        return 1
    if not check_required_libraries():
        return 1
    if not raw_dataset_has_files():
        print(
            "dataset/raw is empty. Run python download_dataset.py, or manually place a downloaded dataset inside dataset/raw/."
        )
        return 1

    for script_name in ["prepare_dataset.py", "train_model.py", "evaluate_model.py"]:
        if not run_step(script_name):
            return 1

    if not MODEL_PATH.exists():
        print(f"Model was not created: {MODEL_PATH}")
        return 1

    print("\nNeuroScan AI model is ready. Run: uvicorn app.main:app --reload")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
