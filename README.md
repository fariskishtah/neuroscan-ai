# NeuroScan AI - Brain MRI Tumor Detection Assistant

NeuroScan AI is a professional medical AI web application for AI-assisted brain MRI review. It lets doctors and clinical staff upload MRI images, run deep learning inference, review confidence scores, inspect Grad-CAM heatmaps, save case history, view dashboard analytics, and generate medical-style PDF reports.

This is a clinical decision support and research demo. It is not a standalone diagnostic system and must be reviewed by a qualified radiologist or physician.

## Features

- Premium medical SaaS interface for clinics and portfolio demos
- Brain MRI upload with drag-and-drop, preview, file validation, and size limits
- Optional patient/case metadata: patient ID, name, age, gender, referring doctor, notes
- TensorFlow/Keras EfficientNetB0 transfer learning model
- AI-assisted result language:
  - Possible Tumor Pattern Detected
  - No Tumor Pattern Detected
- Confidence score and AI suspicion risk level
- Grad-CAM heatmap overlay for model attention explainability
- SQLite database with SQLAlchemy ORM
- Searchable case history with detail, report download, and delete actions
- Dashboard analytics with Chart.js
- Model performance page with accuracy, precision, recall, F1-score, confusion matrix, ROC curve, and training curves
- PDF report generation with ReportLab
- JSON API for prediction and case retrieval

## Tech Stack

Backend:

- Python
- FastAPI
- TensorFlow / Keras
- SQLite
- SQLAlchemy
- Pillow / OpenCV
- ReportLab
- Uvicorn

Frontend:

- HTML
- CSS
- JavaScript
- Bootstrap
- Bootstrap Icons
- Chart.js

## Folder Structure

```text
deep learning project/
|-- app/
|   |-- main.py
|   |-- database.py
|   |-- models.py
|   |-- schemas.py
|   |-- ml_model.py
|   |-- gradcam.py
|   |-- report_generator.py
|   |-- utils.py
|   |-- routes/
|   |   |-- pages.py
|   |   |-- prediction.py
|   |   |-- dashboard.py
|   |   `-- reports.py
|   |-- templates/
|   |-- static/
|   |   |-- css/
|   |   |-- js/
|   |   |-- uploads/
|   |   |-- heatmaps/
|   |   |-- reports/
|   |   `-- assets/
|   `-- saved_model/
|       `-- brain_tumor_model.h5
|-- notebooks/
|-- dataset/
|   |-- raw/
|   |-- train/
|   |-- val/
|   `-- test/
|-- download_dataset.py
|-- prepare_dataset.py
|-- train_model.py
|-- evaluate_model.py
|-- setup_ai_pipeline.py
|-- requirements.txt
|-- README.md
`-- run_app.sh
```

## Dataset Setup

The final training dataset must be generated in this exact structure:

```text
dataset/
|-- train/
|   |-- tumor/
|   `-- no_tumor/
|-- val/
|   |-- tumor/
|   `-- no_tumor/
`-- test/
    |-- tumor/
    `-- no_tumor/
```

The expected class order is `no_tumor` as label 0 and `tumor` as label 1, so the sigmoid output represents tumor probability. Images are resized to 224x224 and converted to RGB.

The project includes a robust raw dataset converter. You can either download a Kaggle dataset or manually place any compatible brain MRI dataset into:

```text
dataset/raw/
```

Supported structures include:

- `Training/glioma`, `Training/meningioma`, `Training/pituitary`, `Training/notumor`
- `Testing/glioma`, `Testing/meningioma`, `Testing/pituitary`, `Testing/notumor`
- `yes` and `no`
- `train`, `test`, `validation`, or unsplit folders

Tumor labels mapped to `tumor`: `glioma`, `meningioma`, `pituitary`, `tumor`, `yes`.

No-tumor labels mapped to `no_tumor`: `notumor`, `no_tumor`, `no tumor`, `no`, `normal`.

Public brain MRI datasets are commonly available on Kaggle and academic repositories. Confirm dataset licensing and patient privacy requirements before use.

## Full AI Setup

Use Python 3.11. Do not use Python 3.14 because TensorFlow may not support it.

### Step 1: Create Environment

```bash
cd "deep learning project"
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### Step 2: Setup Kaggle API Token

Go to Kaggle account settings, click `Create New API Token`, then run:

```bash
pip install kaggle
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

### Step 3: Download Dataset

```bash
python download_dataset.py
```

By default this downloads:

```text
masoudnickparvar/brain-tumor-mri-dataset
```

If Kaggle download is not available, manually place a downloaded dataset into `dataset/raw/`.

### Step 4: Prepare Dataset

```bash
python prepare_dataset.py
```

This converts multi-class or binary raw datasets into:

```text
dataset/train/tumor
dataset/train/no_tumor
dataset/val/tumor
dataset/val/no_tumor
dataset/test/tumor
dataset/test/no_tumor
```

### Step 5: Train Model

```bash
python train_model.py
```

Outputs:

```text
app/saved_model/brain_tumor_model.h5
app/saved_model/brain_tumor_model.keras
app/static/assets/training_history.json
app/static/assets/training_accuracy.png
app/static/assets/training_loss.png
```

### Step 6: Evaluate Model

```bash
python evaluate_model.py
```

Outputs:

```text
app/static/assets/model_metrics.json
app/static/assets/confusion_matrix.png
app/static/assets/roc_curve.png
```

### Step 7: Run Website

```bash
uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000
```

### Optional One-Click Pipeline

After your Kaggle or manual dataset exists in `dataset/raw/`, run:

```bash
python setup_ai_pipeline.py
```

This runs dataset preparation, model training, evaluation, and confirms `app/saved_model/brain_tumor_model.h5` exists.

## Installation

```bash
cd "deep learning project"
python3.11 -m venv .venv
source .venv/bin/activate  # macOS/Linux
.venv\Scripts\activate     # Windows
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

## Training

Train the EfficientNetB0 transfer learning model:

```bash
python train_model.py
```

Optional:

```bash
python train_model.py --epochs 12 --fine-tune-epochs 8 --batch-size 32
```

The script:

- Checks that real images exist
- Loads images from the prepared folder structure
- Resizes images to 224x224
- Converts images to RGB
- Uses data augmentation
- Uses class weights if the dataset is imbalanced
- Trains a frozen EfficientNetB0 base first
- Fine-tunes upper EfficientNet layers
- Saves the model to `app/saved_model/brain_tumor_model.h5`
- Saves a Keras model to `app/saved_model/brain_tumor_model.keras`
- Saves training charts to `app/static/assets/`

## Evaluation

After training, evaluate the model:

```bash
python evaluate_model.py
```

Evaluation outputs are saved to:

```text
app/static/assets/model_metrics.json
app/static/assets/confusion_matrix.png
app/static/assets/roc_curve.png
app/static/assets/training_accuracy.png
app/static/assets/training_loss.png
```

In medical AI, recall/sensitivity is especially important because false negatives can be dangerous.

## Running the Web App

```bash
uvicorn app.main:app --reload
```

Or:

```bash
./run_app.sh
```

Open:

```text
http://127.0.0.1:8000
```

If the model file does not exist, the site will still run and show:

```text
Model file not found. Please train the model first using python train_model.py.
```

## Troubleshooting

- `No images found` means the dataset folders are empty or the raw dataset was not prepared.
- `.gitkeep` files are not images. They only preserve empty folders in Git.
- TensorFlow may not install on Python 3.14. Use Python 3.11.
- If Kaggle download fails, check `~/.kaggle/kaggle.json` credentials and run `chmod 600 ~/.kaggle/kaggle.json`.
- If `dataset/raw` is empty, run `python download_dataset.py` or manually copy a dataset into `dataset/raw/`.
- If a split has zero images in `tumor` or `no_tumor`, check that folder names match known labels such as `glioma`, `meningioma`, `pituitary`, `notumor`, `yes`, or `no`.

## API Documentation

FastAPI interactive docs:

```text
http://127.0.0.1:8000/docs
```

### POST `/api/predict`

Accepts multipart form data:

- `file`: JPG, JPEG, or PNG MRI image
- `patient_id`: optional
- `patient_name`: optional
- `age`: optional
- `gender`: optional
- `doctor_name`: optional
- `notes`: optional

Example:

```bash
curl -X POST "http://127.0.0.1:8000/api/predict" \
  -F "file=@sample_mri.png" \
  -F "patient_id=P-1001" \
  -F "patient_name=Demo Patient" \
  -F "doctor_name=Dr. Smith"
```

Response:

```json
{
  "case_id": 1,
  "prediction": "Possible Tumor Pattern Detected",
  "confidence": 0.964,
  "risk_level": "High AI suspicion",
  "original_image_url": "/static/uploads/scan_x.jpg",
  "heatmap_url": "/static/heatmaps/heatmap_x.jpg",
  "report_url": "/static/reports/case_1_report.pdf"
}
```

### GET `/api/cases`

Returns all saved case summaries.

### GET `/api/cases/{id}`

Returns full details for a saved case.

## Screenshots

Add screenshots here after running the app locally:

- Home page
- Upload page
- Result page with heatmap
- Case history
- Dashboard
- Model performance page
- PDF report sample

## Security and Privacy Basics

This demo includes:

- File type validation
- Image corruption checks
- Upload size limit
- Sanitized metadata and generated filenames
- Controlled storage folders
- No raw local path exposure in API responses
- Graceful model, image, database, and heatmap error handling

This demo does not claim HIPAA, GDPR, or medical device compliance. Production deployment with real patient data requires formal security, privacy, regulatory, clinical validation, audit logging, authentication, authorization, encryption, backup, and monitoring work.

## Medical Disclaimer

NeuroScan AI provides AI-assisted analysis for educational, research, and clinical decision support workflows. It is not a standalone diagnostic system, does not make disease confirmation claims, and requires qualified radiologist or physician review before clinical use.

## Future Improvements

- User authentication and role-based access control
- DICOM support and PACS integration
- Per-case audit logs
- Encrypted storage
- Human-in-the-loop radiology review workflow
- Calibration and threshold tuning
- External validation across multiple MRI datasets
- Multi-class tumor classification
- Docker deployment
- Cloud object storage for scans and reports

---

## 🖼️ Full UI Screenshots Gallery

Additional screenshots showing the NeuroScan AI interface, analysis pages, report workflow, dashboard, and case management screens.

<p align="center">
  <img src="docs/screenshots/screenshot-01.png" width="45%" />
  <img src="docs/screenshots/screenshot-02.png" width="45%" />
</p>

<p align="center">
  <img src="docs/screenshots/screenshot-03.png" width="45%" />
  <img src="docs/screenshots/screenshot-04.png" width="45%" />
</p>

<p align="center">
  <img src="docs/screenshots/screenshot-05.png" width="45%" />
  <img src="docs/screenshots/screenshot-06.png" width="45%" />
</p>

<p align="center">
  <img src="docs/screenshots/screenshot-07.png" width="45%" />
  <img src="docs/screenshots/screenshot-08.png" width="45%" />
</p>

<p align="center">
  <img src="docs/screenshots/screenshot-09.png" width="45%" />
  <img src="docs/screenshots/screenshot-10.png" width="45%" />
</p>

