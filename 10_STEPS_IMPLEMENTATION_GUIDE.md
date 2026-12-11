# PlantCare AI: 10-Step End-to-End Implementation Guide

**Project Name**: AI Plant Disease Diagnostic System  
**Dataset**: [`Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified`](https://huggingface.co/datasets/Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified) (Hugging Face)  
**Technology Stack**: React 18 (Vite) • FastAPI (Python) • TensorFlow/Keras Transfer Learning (MobileNetV2)  
**Standalone PDF File**: [`10_STEPS_IMPLEMENTATION_GUIDE.pdf`](file:///d:/Plant/Plant-Disease-Detector/10_STEPS_IMPLEMENTATION_GUIDE.pdf)

---

## Quick Navigation
- [Step 1: Environment Setup & Toolchain Configuration](#step-1-environment-setup--toolchain-configuration)
- [Step 2: Dataset Acquisition & Multimodal Inspection](#step-2-dataset-acquisition--multimodal-inspection)
- [Step 3: Data Preprocessing & Augmentation Pipeline](#step-3-data-preprocessing--augmentation-pipeline)
- [Step 4: AI Model Architecture (MobileNetV2)](#step-4-ai-model-architecture-mobilenetv2)
- [Step 5: Model Training, Fine-Tuning & Evaluation](#step-5-model-training-fine-tuning--evaluation)
- [Step 6: Disease Advisory Knowledge Base Extraction](#step-6-disease-advisory-knowledge-base-extraction)
- [Step 7: FastAPI Backend & Inference Endpoint](#step-7-fastapi-backend--inference-endpoint)
- [Step 8: React UI & Interactive Frontend Components](#step-8-react-ui--interactive-frontend-components)
- [Step 9: System Integration, Edge Cases & Uncertainty Handling](#step-9-system-integration-edge-cases--uncertainty-handling)
- [Step 10: Production Build, Deployment & Portfolio Documentation](#step-10-production-build-deployment--portfolio-documentation)

---

## Step 1: Environment Setup & Toolchain Configuration
> **Goal**: Prepare development tooling, Python virtual environments, and Node package managers without conflicting dependencies.

- [x] Install **Python 3.10+** and **Node.js v18+ LTS**.
- [x] Create and activate a Python virtual environment:
  ```bash
  cd backend
  python -m venv venv
  # On Windows:
  venv\Scripts\activate
  # On Linux/macOS:
  source venv/bin/activate
  ```
- [x] Install backend dependencies: `pip install -r requirements.txt`
- [x] Install ML training packages: `pip install -r ../ml/requirements.txt`
- [x] Install frontend dependencies:
  ```bash
  cd ../frontend
  npm install
  ```
- **Milestone Deliverable**: Operational local runtime for both Python and Node with all libraries installed.

---

## Step 2: Dataset Acquisition & Multimodal Inspection
> **Goal**: Stream and inspect the `Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified` dataset from Hugging Face.

- [x] Verify access to the Hugging Face dataset via `ml/dataset_loader.py`.
- [x] Run the dataset streaming mode to avoid downloading giant files prematurely:
  ```python
  from datasets import load_dataset
  dataset = load_dataset("Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified", split="train", streaming=True)
  sample = next(iter(dataset))
  print(sample.keys())  # image, label, symptom text, etc.
  ```
- [x] Catalog supported plant species (e.g., Tomato, Potato, Corn, Apple) and disease conditions.
- [x] Verify image properties (RGB format, dimensions) and verify paired text descriptions (symptoms, remedies).
- **Milestone Deliverable**: Documented class list and verified data-streaming pipeline.

---

## Step 3: Data Preprocessing & Augmentation Pipeline
> **Goal**: Convert raw images into standardized numerical tensors and prevent data leakage across splits.

- [x] Partition the dataset into **Train (70%)**, **Validation (15%)**, and **Held-out Test (15%)** sets.
- [x] Resize all images to a standardized resolution: `224 × 224` pixels with 3 RGB color channels.
- [x] Apply MobileNetV2 pixel normalization (scaling between `[-1, 1]` or `[0, 1]`).
- [x] Configure training-only data augmentation:
  - Random horizontal and vertical flips
  - Subtle rotations (±15°)
  - Mild zoom and brightness variation
- [x] Export the exact class-to-index mapping into `ml/class_names.json`.
- **Milestone Deliverable**: Standardized preprocessing functions shared across training and backend inference.

---

## Step 4: AI Model Architecture (MobileNetV2)
> **Goal**: Build a lightweight convolutional neural network leveraging ImageNet pretrained weights.

- [x] Instantiate the pretrained **MobileNetV2** backbone without top layers:
  ```python
  base_model = tf.keras.applications.MobileNetV2(
      input_shape=(224, 224, 3),
      include_top=False,
      weights='imagenet'
  )
  base_model.trainable = False
  ```
- [x] Add the classification head:
  - `GlobalAveragePooling2D()`
  - `Dropout(0.25)` to prevent overfitting
  - `Dense(NUM_CLASSES, activation='softmax')`
- [x] Compile model with **Adam** (`learning_rate=1e-3`) and **Categorical Cross-Entropy**.
- **Milestone Deliverable**: Functional model graph ready for training.

---

## Step 5: Model Training, Fine-Tuning & Evaluation
> **Goal**: Train the classification head, fine-tune deep layers, and validate model metrics on unseen data.

- [x] Train the classification head for 10–15 epochs.
- [x] Add callbacks:
  - `EarlyStopping(monitor='val_loss', patience=3)`
  - `ModelCheckpoint('best_model.keras', save_best_only=True)`
- [x] **Fine-Tuning**: Unfreeze the top 20–30 layers of MobileNetV2 and train with a reduced learning rate (`1e-5`).
- [x] Evaluate on held-out test data:
  - Calculate overall **Accuracy** (target ≥ 90%).
  - Compute per-class **Precision**, **Recall**, and **F1-Score**.
  - Generate a **Confusion Matrix** to spot easily confused leaf conditions.
- [x] Export the final model to `backend/models/plant_disease_model.keras`.
- **Milestone Deliverable**: High-accuracy saved model artifact accompanied by documented evaluation metrics.

---

## Step 6: Disease Advisory Knowledge Base Extraction
> **Goal**: Structure the paired text from the dataset into a queryable knowledge base for treatments and symptoms.

- [x] Extract the symptom and treatment text fields paired with each disease in the dataset.
- [x] Create `backend/app/disease_info.json` mapping each class key to:
  - Common plant name & scientific condition name
  - Typical visual symptoms
  - Severity level (Low / Moderate / High)
  - Actionable remedies (organic sprays, sanitation, chemical controls)
- [x] Add fallback advisory entries for low-confidence inferences (< 70%).
- **Milestone Deliverable**: Queryable advisory JSON mapping class predictions to clear agricultural recommendations.

---

## Step 7: FastAPI Backend & Inference Endpoint
> **Goal**: Expose fast RESTful API endpoints for validation, image processing, and inference.

- [x] Implement singleton model loading on application startup in `app/services/detector.py`.
- [x] Build `POST /api/predict`:
  - Validate image format (JPEG, PNG, WEBP) and byte integrity with Pillow.
  - Preprocess image using the exact pipeline from Step 3.
  - Perform `model.predict()` to obtain probabilities.
  - Match highest probability class with `disease_info.json`.
- [x] Build `GET /api/health` and `GET /api/supported-plants`.
- [x] Test endpoints using Swagger UI at `http://localhost:8000/docs`.
- **Milestone Deliverable**: Complete backend API responding with structured JSON predictions within 3 seconds.

---

## Step 8: React UI & Interactive Frontend Components
> **Goal**: Build an intuitive, responsive web application connecting user uploads with backend diagnosis.

- [x] Create drag-and-drop file upload zone with instant image preview (`ImageUpload.jsx`).
- [x] Create diagnosis results display (`PredictionResult.jsx`):
  - Disease name & plant species
  - Confidence percentage progress bar
  - Severity indicator tag
  - Bulleted recommendations & treatments
- [x] Display real-time API health status badge in the header (`Header.jsx`).
- [x] Implement all UI states: Initial, Image Loaded, Diagnosing (with spinner), Result, and Error Alert.
- [x] Verify Vite proxy routing `/api` requests to backend port `8000`.
- **Milestone Deliverable**: Fully responsive, user-friendly frontend communicating with the FastAPI backend.

---

## Step 9: System Integration, Edge Cases & Uncertainty Handling
> **Goal**: Rigorously verify system stability against invalid files, unknown plants, and poor lighting.

- [x] Test valid plant leaf uploads from multiple crops.
- [x] Verify rejection of invalid inputs (corrupted images, non-image files renamed as `.jpg`).
- [x] Test out-of-distribution / non-leaf images: verify low confidence (< 70%) triggers an uncertainty warning.
- [x] Verify the medical/agricultural disclaimer is clearly visible on every result.
- [x] Test responsive layout across mobile, tablet, and desktop screens.
- **Milestone Deliverable**: Robust application meeting all Acceptance Criteria from Section 11 of the PRD.

---

## Step 10: Production Build, Deployment & Portfolio Documentation
> **Goal**: Package, deploy, and document the project for demonstrations and portfolio reviews.

- [x] Generate production frontend build: `npm run build`.
- [x] Configure production environment variables (`CORS_ORIGINS`, `HOST`, `PORT`, `MODEL_PATH`).
- [ ] Deploy backend to cloud host (e.g. Render, Railway, Hugging Face Spaces, or Docker).
- [ ] Deploy frontend to static host (e.g. Vercel, Netlify, or GitHub Pages).
- [x] Complete root `README.md`:
  - Architecture diagram
  - Live demo link
  - Screenshots & sample prediction outputs
  - Step-by-step instructions for running locally
- **Milestone Deliverable**: Deployed, portfolio-ready application with full documentation.

