import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv

load_dotenv()

BACKEND_DIR = Path(__file__).resolve().parents[1]


class Settings:
    PROJECT_NAME: str = "Plant Disease Detector API"
    VERSION: str = "1.0.0"
    HOST: str = os.getenv("HOST", "127.0.0.1")
    PORT: int = int(os.getenv("PORT", "8000"))

    # Allowed CORS origins
    CORS_ORIGINS: List[str] = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
        ).split(",")
        if origin.strip()
    ]

    MODEL_PATH: str = os.getenv("MODEL_PATH", "models/plant_disease_model.keras")
    CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.70"))
    MAX_UPLOAD_BYTES: int = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))

    @property
    def resolved_model_path(self) -> Path:
        candidate = Path(self.MODEL_PATH)
        return candidate if candidate.is_absolute() else (BACKEND_DIR / candidate)


settings = Settings()
