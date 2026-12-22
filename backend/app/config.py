import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv

load_dotenv()

BACKEND_DIR = Path(__file__).resolve().parents[1]


class Settings:
    PROJECT_NAME: str = "Plant Disease Detector API"
    VERSION: str = "2.0.0"
    HOST: str = os.getenv("HOST", "127.0.0.1")
    PORT: int = int(os.getenv("PORT", "8000"))

    # Allowed CORS origins
    CORS_ORIGINS: List[str] = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://localhost:8080",
        ).split(",")
        if origin.strip()
    ]

    MODEL_PATH: str = os.getenv("MODEL_PATH", "models/plant_disease_model.keras")
    CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.70"))
    MAX_UPLOAD_BYTES: int = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    STORE_REGION: str = os.getenv("STORE_REGION", "IN").upper()

    DATABASE_PATH: str = os.getenv("DATABASE_PATH", "data/plantcare.db")
    JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "plantcare-dev-secret-change-in-production")
    JWT_ALGORITHM: str = os.getenv("JWT_ALGORITHM", "HS256")
    JWT_EXPIRE_MINUTES: int = int(os.getenv("JWT_EXPIRE_MINUTES", str(60 * 24 * 7)))
    SAVE_HISTORY_THUMBNAILS: bool = os.getenv("SAVE_HISTORY_THUMBNAILS", "true").lower() == "true"

    @property
    def resolved_model_path(self) -> Path:
        candidate = Path(self.MODEL_PATH)
        return candidate if candidate.is_absolute() else (BACKEND_DIR / candidate)

    @property
    def resolved_database_path(self) -> Path:
        candidate = Path(self.DATABASE_PATH)
        return candidate if candidate.is_absolute() else (BACKEND_DIR / candidate)


settings = Settings()
