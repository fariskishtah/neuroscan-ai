from __future__ import annotations

import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"
RAW_DIR = DATASET_DIR / "raw"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
SEED = 42

TRAIN_SPLIT_NAMES = {"train", "training"}
VAL_SPLIT_NAMES = {"val", "valid", "validation", "validate"}
TEST_SPLIT_NAMES = {"test", "testing"}

NO_TUMOR_KEYS = {
    "no",
    "normal",
    "notumor",
    "no tumor",
    "no tumors",
    "no tumour",
    "notumour",
    "no_tumor",
    "no_tumour",
}
TUMOR_KEYS = {
    "yes",
    "tumor",
    "tumour",
    "brain tumor",
    "brain tumour",
    "glioma",
    "meningioma",
    "pituitary",
    "pituitary tumor",
    "pituitary tumour",
}


class DatasetPreparationError(RuntimeError):
    """Raised for dataset issues that the user can fix."""


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    label: str
    split: str | None


def normalize_name(value: str) -> str:
    cleaned = value.lower().replace("-", " ").replace("_", " ")
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", cleaned)
    return " ".join(cleaned.split())


def label_from_path(path: Path) -> str | None:
    for part in reversed(path.parent.parts):
        normalized = normalize_name(part)
        compact = normalized.replace(" ", "")
        if normalized in NO_TUMOR_KEYS or compact in {key.replace(" ", "") for key in NO_TUMOR_KEYS}:
            return "no_tumor"
        if normalized in TUMOR_KEYS or compact in {key.replace(" ", "") for key in TUMOR_KEYS}:
            return "tumor"
    return None


def split_from_path(path: Path) -> str | None:
    for part in path.parent.parts:
        normalized = normalize_name(part)
        if normalized in TRAIN_SPLIT_NAMES:
            return "train"
        if normalized in VAL_SPLIT_NAMES:
            return "val"
        if normalized in TEST_SPLIT_NAMES:
            return "test"
    return None


def is_image_file(path: Path) -> bool:
    if path.name.startswith(".") or path.name == ".gitkeep":
        return False
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def verify_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def collect_records() -> list[ImageRecord]:
    if not RAW_DIR.exists() or not any(RAW_DIR.iterdir()):
        raise DatasetPreparationError(
            "dataset/raw is empty. Run python download_dataset.py or manually place a dataset inside dataset/raw/."
        )

    records: list[ImageRecord] = []
    skipped = Counter()
    for path in sorted(RAW_DIR.rglob("*")):
        if not is_image_file(path):
            continue
        label = label_from_path(path)
        if label is None:
            skipped["unknown_label"] += 1
            continue
        if not verify_image(path):
            skipped["invalid_image"] += 1
            continue
        records.append(ImageRecord(path=path, label=label, split=split_from_path(path)))

    if skipped:
        print(f"Skipped files: {dict(skipped)}")
    if not records:
        raise DatasetPreparationError(
            "No usable MRI images were found in dataset/raw. Expected folders such as Training/glioma, Training/notumor, yes, or no."
        )
    return records


def stratified_split(records: list[ImageRecord], train_ratio: float = 0.70, val_ratio: float = 0.15):
    rng = random.Random(SEED)
    result = {"train": [], "val": [], "test": []}
    grouped: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        grouped[record.label].append(record)

    for label, items in grouped.items():
        items = list(items)
        rng.shuffle(items)
        total = len(items)
        if total < 3:
            raise DatasetPreparationError(
                f"Class '{label}' has only {total} images. Need at least 3 images per class for train/val/test splits."
            )

        val_count = max(1, round(total * val_ratio))
        test_count = max(1, round(total * (1.0 - train_ratio - val_ratio)))
        if val_count + test_count >= total:
            val_count = 1
            test_count = 1
        train_count = total - val_count - test_count

        result["train"].extend(items[:train_count])
        result["val"].extend(items[train_count : train_count + val_count])
        result["test"].extend(items[train_count + val_count :])
    return result


def move_from_train_to_split(splits: dict[str, list[ImageRecord]], target_split: str) -> None:
    rng = random.Random(SEED)
    for label in ["tumor", "no_tumor"]:
        if any(record.label == label for record in splits[target_split]):
            continue

        train_items = [record for record in splits["train"] if record.label == label]
        if len(train_items) < 3:
            raise DatasetPreparationError(
                f"Cannot create {target_split} split for '{label}'. Need more training images for this class."
            )
        rng.shuffle(train_items)
        move_count = max(1, round(len(train_items) * 0.15))
        move_count = min(move_count, len(train_items) - 1)
        selected = set(train_items[:move_count])
        splits["train"] = [record for record in splits["train"] if record not in selected]
        splits[target_split].extend(selected)


def build_splits(records: list[ImageRecord]) -> dict[str, list[ImageRecord]]:
    explicit = [record for record in records if record.split in {"train", "val", "test"}]
    unsplit = [record for record in records if record.split is None]

    if not explicit:
        print("No existing split folders detected. Creating 70/15/15 stratified split from dataset/raw.")
        return stratified_split(records)

    print("Detected existing split folders. Preserving them where possible.")
    splits = {"train": [], "val": [], "test": []}
    for record in explicit:
        splits[record.split].append(record)

    if unsplit:
        print(f"Found {len(unsplit)} images without split folders. Adding them with a 70/15/15 split.")
        extra = stratified_split(unsplit)
        for split_name, split_records in extra.items():
            splits[split_name].extend(split_records)

    if not splits["train"]:
        raise DatasetPreparationError("No training images were detected. Check dataset/raw structure.")
    if not splits["val"]:
        print("No validation folder detected. Creating validation split from training data.")
        move_from_train_to_split(splits, "val")
    if not splits["test"]:
        print("No test folder detected. Creating test split from training data.")
        move_from_train_to_split(splits, "test")
    return splits


def clear_generated_dirs() -> None:
    for base in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
        for label in ["tumor", "no_tumor"]:
            target = base / label
            if target.exists():
                shutil.rmtree(target)
            target.mkdir(parents=True, exist_ok=True)


def safe_filename(source: Path, index: int) -> str:
    stem = normalize_name(source.stem).replace(" ", "_") or "image"
    return f"{index:06d}_{stem}{source.suffix.lower()}"


def copy_splits(splits: dict[str, list[ImageRecord]]) -> None:
    clear_generated_dirs()
    counters = Counter()
    for split_name, records in splits.items():
        for record in records:
            counters[(split_name, record.label)] += 1
            index = counters[(split_name, record.label)]
            destination = DATASET_DIR / split_name / record.label / safe_filename(record.path, index)
            shutil.copy2(record.path, destination)


def count_generated_images() -> dict[tuple[str, str], int]:
    counts = {}
    for split_name in ["train", "val", "test"]:
        for label in ["tumor", "no_tumor"]:
            folder = DATASET_DIR / split_name / label
            counts[(split_name, label)] = sum(1 for path in folder.rglob("*") if is_image_file(path))
    return counts


def validate_counts(counts: dict[tuple[str, str], int]) -> None:
    empty = [f"{split}/{label}" for (split, label), count in counts.items() if count == 0]
    if empty:
        raise DatasetPreparationError(
            "Dataset preparation produced empty class folders: "
            + ", ".join(empty)
            + ". Check that dataset/raw contains both tumor and no_tumor examples."
        )


def print_counts(counts: dict[tuple[str, str], int]) -> None:
    print("\nPrepared dataset counts")
    print("-----------------------")
    for split_name in ["train", "val", "test"]:
        for label in ["tumor", "no_tumor"]:
            print(f"{split_name}/{label}: {counts[(split_name, label)]}")


def main() -> int:
    print("NeuroScan AI dataset preparation")
    print("---------------------------------")
    try:
        records = collect_records()
        print(f"Found {len(records)} labeled image files in dataset/raw.")
        splits = build_splits(records)
        copy_splits(splits)
        counts = count_generated_images()
        print_counts(counts)
        validate_counts(counts)
    except DatasetPreparationError as exc:
        print(f"\nDataset preparation stopped: {exc}")
        return 1

    print("\nDataset is ready.")
    print("Next step: python train_model.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

