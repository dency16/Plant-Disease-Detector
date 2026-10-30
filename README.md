# 🌿 Plant Disease Detector

An end-to-end fullstack application for detecting and diagnosing plant diseases from leaf imagery using Computer Vision and Machine Learning.

---

## 📁 Project Structure

```
Plant-Disease-Detector/
├── backend/                  # FastAPI Application
│   ├── app/
│   │   ├── api/
│   │   │   └── routes.py     # API endpoints (/predict, /health, /supported-plants)
│   │   ├── services/
│   │   │   └── detector.py   # Model inference & disease prediction logic
│   │   ├── config.py         # App settings & CORS configuration
│   │   └── main.py           # FastAPI entry point
│   ├── requirements.txt      # Python dependencies
│   ├── .env.example          # Environment variables template
│   └── README.md
│
├── frontend/                 # React Application (Vite)
│   ├── src/
│   │   ├── components/
│   │   │   ├── Header.jsx           # Top navigation & backend status indicator
│   │   │   ├── ImageUpload.jsx      # Drag & drop image upload with preview
│   │   │   └── PredictionResult.jsx # Diagnosis & recommendation display
│   │   ├── services/
│   │   │   └── api.js               # API service connecting to FastAPI backend
│   │   ├── App.jsx                  # Main application state & layout
│   │   ├── App.css                  # UI styling
│   │   └── main.jsx                 # React root mount
│   ├── package.json          # Node dependencies & scripts
│   ├── vite.config.js        # Vite dev server & proxy settings
│   └── README.md
│
├── ml/                       # Machine Learning & Dataset Pipeline
│   ├── dataset_loader.py     # Loader script for Hugging Face image-text dataset
│   └── requirements.txt      # Training & dataset dependencies
│
├── docs/                     # Project Documentation & Specifications
│   └── PRD.md                # PlantCare AI Product Requirements Document
│
├── PRD.md                    # Root PRD copy
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start Guide

### 1. Start the Backend (FastAPI)
```bash
cd backend

# Create & activate virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start the server
uvicorn app.main:app --reload --port 8000
```
- **Backend API**: `http://localhost:8000`
- **Interactive Swagger Docs**: `http://localhost:8000/docs`

---

### 2. Start the Frontend (React + Vite)
```bash
cd frontend

# Install packages
npm install

# Start Vite dev server
npm run dev
```
- **Frontend Web App**: `http://localhost:5173`

