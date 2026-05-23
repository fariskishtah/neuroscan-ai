from __future__ import annotations

import importlib.util
import os
import shutil
import stat
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "dataset" / "raw"
DEFAULT_DATASET_SLUG = "masoudnickparvar/brain-tumor-mri-dataset"


class DatasetDownloadError(RuntimeError):
    """Raised for user-actionable dataset download problems."""


def package_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def print_kaggle_credentials_help() -> None:
    print(
        "\nKaggle API credentials were not found or could not be used.\n"
        "Fix:\n"
        "1. Go to Kaggle account settings.\n"
        "2. Click Create New API Token.\n"
        "3. Put kaggle.json in ~/.kaggle/kaggle.json.\n"
        "4. Run: chmod 600 ~/.kaggle/kaggle.json\n\n"
        "Commands:\n"
        "mkdir -p ~/.kaggle\n"
        "mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json\n"
        "chmod 600 ~/.kaggle/kaggle.json\n"
    )


def has_kaggle_credentials() -> bool:
    env_ready = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    return env_ready or kaggle_json.exists()


def prepare_raw_dir() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)


def download_with_kaggle(slug: str) -> None:
    if not has_kaggle_credentials():
        print_kaggle_credentials_help()
        raise DatasetDownloadError("Kaggle credentials are missing.")

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise DatasetDownloadError("The kaggle package is not installed. Run: pip install kaggle") from exc

    print(f"Downloading Kaggle dataset: {slug}")
    print(f"Destination: {RAW_DIR}")
    try:
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(slug, path=str(RAW_DIR), unzip=True, quiet=False)
    except Exception as exc:  # noqa: BLE001
        print_kaggle_credentials_help()
        raise DatasetDownloadError(f"Kaggle download failed: {exc}") from exc


def copy_tree_contents(source: Path, destination: Path) -> None:
    for item in source.iterdir():
        target = destination / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def download_with_kagglehub(slug: str) -> None:
    try:
        import kagglehub
    except ImportError as exc:
        raise DatasetDownloadError("The kagglehub package is not installed. Run: pip install kagglehub") from exc

    print(f"Downloading Kaggle dataset with kagglehub: {slug}")
    try:
        cached_path = Path(kagglehub.dataset_download(slug))
    except Exception as exc:  # noqa: BLE001
        raise DatasetDownloadError(f"kagglehub download failed: {exc}") from exc

    print(f"Copying downloaded files from {cached_path} to {RAW_DIR}")
    copy_tree_contents(cached_path, RAW_DIR)


def raw_dir_has_files() -> bool:
    return any(path.is_file() for path in RAW_DIR.rglob("*"))


def main() -> int:
    print("NeuroScan AI dataset downloader")
    print("--------------------------------")
    prepare_raw_dir()

    kaggle_available = package_available("kaggle")
    kagglehub_available = package_available("kagglehub")
    if not kaggle_available and not kagglehub_available:
        print(
            "Neither kaggle nor kagglehub is installed.\n"
            "Install one of them, preferably:\n"
            "pip install kaggle\n"
        )
        print_kaggle_credentials_help()
        return 1

    try:
        if kaggle_available:
            download_with_kaggle(DEFAULT_DATASET_SLUG)
        else:
            download_with_kagglehub(DEFAULT_DATASET_SLUG)
    except DatasetDownloadError as exc:
        print(f"\nDownload stopped: {exc}")
        return 1

    if raw_dir_has_files():
        print("\nDataset download complete.")
        print(f"Raw dataset location: {RAW_DIR}")
        print("Next step: python prepare_dataset.py")
        return 0

    print("\nDownload finished, but dataset/raw is still empty.")
    print("Check Kaggle credentials, dataset access, and network connection.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

