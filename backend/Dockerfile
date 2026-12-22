FROM python:3.11-slim

WORKDIR /workspace

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    MODEL_PATH=models/plant_disease_model.keras \
    DATABASE_PATH=data/plantcare.db

COPY backend/requirements.txt /workspace/backend/requirements.txt
RUN pip install --no-cache-dir -r /workspace/backend/requirements.txt

COPY ml/__init__.py /workspace/ml/__init__.py
COPY ml/preprocess.py /workspace/ml/preprocess.py
COPY ml/plant_taxonomy.py /workspace/ml/plant_taxonomy.py
COPY ml/class_names.json /workspace/ml/class_names.json
COPY ml/plant_names.json /workspace/ml/plant_names.json
COPY backend /workspace/backend

WORKDIR /workspace/backend

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host ${HOST} --port ${PORT}"]
