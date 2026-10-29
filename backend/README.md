# Plant Disease Detector - Backend (FastAPI)

FastAPI-powered backend service for diagnosing plant diseases from uploaded leaf images.

## Features
- **FastAPI** with automatic interactive API documentation (`/docs` & `/redoc`).
- **CORS Support** preconfigured for frontend communication (Vite / React).
- **Image validation** and modular inference service architecture (`app/services/detector.py`).
- **Pydantic Schemas** for clean input/output typing.

## Getting Started

### 1. Create a Virtual Environment
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Development Server
```bash
uvicorn app.main:app --reload --port 8000
```
Or directly:
```bash
python -m app.main
```

The API will be available at: `http://localhost:8000`  
Swagger UI documentation: `http://localhost:8000/docs`

