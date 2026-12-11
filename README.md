# FloraGuard (PlantCare AI) — Plant Disease Detector

An end-to-end full-stack AI application that analyzes uploaded plant-leaf images using MobileNetV2 transfer learning, predicts plant disease classes with confidence scores, and returns structured agricultural symptoms and treatment guidance.

> **Live Demo**: Local development & Docker deployment ready (`http://localhost:5173` / `http://localhost:8080`). Add your public deployment URL here after hosting on Render/Railway/Hugging Face Spaces + Vercel/Netlify.

---

## System Architecture

```mermaid
flowchart LR
    U["User Browser (React 18 + Vite)"] -->|"POST /api/predict (JPEG/PNG/WEBP)"| API["FastAPI Backend (/api)"]
    API -->|"Validate bytes & resize 224x224 [-1, 1]"| PREP["Shared Preprocessing (ml/preprocess.py)"]
    PREP --> MODEL["MobileNetV2 Model (plant_disease_model.keras)"]
    MODEL -->|"Top class & probability"| KB["Advisory Lookup (disease_info.json)"]
    KB -->|"< 70% fallback or matched remedy"| API
    API -->|"Structured JSON + disclaimer"| U
```

---

## Project Structure

```text
Plant-Disease-Detector/
├── backend/
│   ├── app/
│   │   ├── api/routes.py               # /api/health, /api/supported-plants, /api/predict
│   │   ├── services/
│   │   │   ├── advisory.py             # disease_info.json lookup & < 70% fallback
│   │   │   ├── detector.py             # Singleton model loading & inference service
│   │   │   └── preprocessing.py        # Shared Step 3 preprocessing adapter
│   │   ├── config.py                   # HOST, PORT, CORS_ORIGINS, MODEL_PATH settings
│   │   ├── disease_info.json           # Extracted symptom & treatment knowledge base
│   │   └── main.py                     # FastAPI application entry point
│   ├── models/
│   │   └── plant_disease_model.keras   # Trained & fine-tuned MobileNetV2 artifact
│   ├── tests/test_api_integration.py   # End-to-end HTTP, edge-case & latency tests
│   ├── Dockerfile
│   ├── .env.example
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Header.jsx              # Branding & live API health badge
│   │   │   ├── ImageUpload.jsx         # Drag-and-drop uploader, validation & preview
│   │   │   └── PredictionResult.jsx    # Progress bar, <70% warning, symptoms, remedies & disclaimer
│   │   ├── services/api.js             # API client defaulting to /api proxy
│   │   ├── App.jsx
│   │   └── App.css
│   ├── Dockerfile
│   ├── nginx.conf
│   ├── .env.example
│   └── vite.config.js                  # Dev proxy (/api -> http://127.0.0.1:8000)
│
├── ml/
│   ├── dataset_loader.py               # Hugging Face streaming loader
│   ├── catalog_classes.py              # Class-to-index exporter
│   ├── data_pipeline.py                # Hash deduplication & stratified 70/15/15 split
│   ├── preprocess.py                   # 224x224 RGB [-1, 1] normalization & training augmentation
│   ├── model.py                        # MobileNetV2 backbone + classification head & unfreezing
│   ├── train.py                        # Head training + fine-tuning pipeline
│   ├── evaluate.py                     # Accuracy, P/R/F1, confusion matrix & report
│   ├── extract_disease_info.py         # Paired-text knowledge base extractor
│   ├── class_names.json                # Active class-to-index mapping
│   ├── artifacts/                      # Evaluation JSON, confusion matrix PNG, checkpoints
│   └── tests/                          # Unit/integration suites for Steps 3–6
│
├── docs/
│   ├── PRD.md
│   ├── 10_STEPS_IMPLEMENTATION_GUIDE.md
│   └── model_evaluation.md
├── docker-compose.yml
├── 10_STEPS_IMPLEMENTATION_GUIDE.md
└── README.md
```

---

## Model Evaluation Summary

Trained on deduplicated samples from [`Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified`](https://huggingface.co/datasets/Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified) (70% train / 15% val / 15% test; 10 head epochs at `1e-3` + 5 fine-tuning epochs on top 25 layers at `1e-5`):

- **Scope**: 927 unique samples across 8 classes (`train=648`, `val=139`, `test=140`)
- **Held-out Test Accuracy**: **97.14%**
- **Macro Avg (Precision / Recall / F1)**: `0.9594` / `0.9510` / `0.9497`
- **Weighted Avg (Precision / Recall / F1)**: `0.9749` / `0.9714` / `0.9704`
- Full per-class breakdown & confusion pairs: [docs/model_evaluation.md](docs/model_evaluation.md) and `ml/artifacts/confusion_matrix.png`.

---

## Sample Prediction Output (`POST /api/predict`)

```json
{
  "filename": "leaf_sample.jpg",
  "predicted_class": "Tomato Target Spot",
  "plant": "Tomato",
  "disease": "Tomato Target Spot",
  "scientific_name": "Corynespora cassiicola",
  "status": "Diseased",
  "confidence": 0.9642,
  "severity": "Moderate",
  "description": "Some patches on the leaves, with a lighter central color and a light brown color...",
  "visual_symptoms": [
    "Some patches on the leaves, with a lighter central color and a light brown color, surrounded by dark colors and a nearly circular shape."
  ],
  "recommendations": [
    "[Sanitation] Remove heavily spotted lower leaves from the inner crown and clear all plant debris at the end of the season.",
    "[Organic / Cultural] Apply copper or biological protectant sprays (e.g., Bacillus amyloliquefaciens) early when warm, humid conditions favor spread."
  ],
  "is_low_confidence": false,
  "uncertainty_warning": null,
  "disclaimer": "AI screening result only — not a confirmed laboratory diagnosis. Inspect multiple leaves on the plant and consult a local agricultural extension specialist before applying chemical treatments."
}
```

---

## Running Locally

### 1. Backend (FastAPI)

```bash
cd backend
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- API root: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health endpoint: `http://127.0.0.1:8000/api/health`

### 2. Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev
```

- Web app: `http://localhost:5173` (Vite proxies `/api/*` to `http://127.0.0.1:8000`)
- Production build: `npm run build` (outputs to `frontend/dist/`)

### 3. ML Training & Knowledge Base Extraction (Optional)

From the repository root using the activated virtual environment:

```bash
# Train, fine-tune, evaluate, and export backend/models/plant_disease_model.keras
python -m ml.train --source hf --max-samples 1500 --top-classes 8 --min-samples-per-class 20 --head-epochs 10 --fine-tune-epochs 5

# Extract paired symptoms & build backend/app/disease_info.json
python -m ml.extract_disease_info
```

### 4. Running Automated Tests

```bash
python -m unittest ml.tests.test_step3_pipeline ml.tests.test_step4_5_pipeline ml.tests.test_step6_advisory backend.tests.test_api_integration -v
```

---

## Docker Deployment

Run both services together with production Nginx static hosting and `/api` proxying:

```bash
docker compose up --build
```

- Frontend (Nginx): `http://localhost:8080`
- Backend (FastAPI): `http://localhost:8000`

### Environment Variables

- **Backend** (`backend/.env.example`): `HOST`, `PORT`, `CORS_ORIGINS`, `MODEL_PATH`, `CONFIDENCE_THRESHOLD`, `MAX_UPLOAD_BYTES`
- **Frontend** (`frontend/.env.example`): `VITE_API_URL` (defaults to `/api` for Vite proxy / Nginx reverse proxy; set to your deployed backend URL such as `https://your-api.onrender.com/api` when hosting separately).
