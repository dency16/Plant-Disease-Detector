# Implementation Plan: Plant Type Detection, Medicines & Purchase Links, Login, Scan History & Multilingual UI (EN / GU / HI)

**Target Capabilities**:
1. **Accurate Plant Type (Species) Detection** — Identify the plant species (e.g., Tomato, Grape, Corn, Citrus, Peach, Apple, Potato) on *both* healthy and diseased leaves, with its own plant confidence score.
2. **Disease Medicine Recommendations & Purchase Links** — When a disease or pest is detected (with confidence `>= 70%`), display structured treatment medicines (name, active ingredient, category, usage guidance) alongside working purchase links.
3. **User Authentication & Prediction History** — Register/login flow with persistent user accounts; once logged in, automatically save every scan and display the user's full **Scan History** (with plant, diagnosis, confidence, saved medicines/links, and delete/clear privacy controls).
4. **Gujarati & Hindi Localization** — Full language switcher (`English` / `ગુજરાતી` / `हिन्दी`) across the React UI, Auth/History pages, and backend disease/medicine advisories.

---

## Current Gaps in the Codebase

1. **Generic Healthy & Pest Classes ([ml/class_names.json](file:///d:/Plant/Plant-Disease-Detector/ml/class_names.json))**:
   - The active model ([backend/models/plant_disease_model.keras](file:///d:/Plant/Plant-Disease-Detector/backend/models/plant_disease_model.keras)) predicts 8 classes where healthy leaves share one generic `"Healthy"` label (`plant: "Plant Leaf (Healthy)"` in [backend/app/disease_info.json](file:///d:/Plant/Plant-Disease-Detector/backend/app/disease_info.json)) and `"Lycorma Delicatula"` is a pest label without a single host plant.
2. **No Structured Medicines or Purchase Links**:
   - [backend/app/disease_info.json](file:///d:/Plant/Plant-Disease-Detector/backend/app/disease_info.json) stores text arrays (`remedies`, `recommendations`), without structured medicine objects or buy URLs.
3. **No Database, Auth, or History**:
   - There is currently no database, user table, authentication middleware, or scan-history endpoints/UI.

---

## Execution Steps

### Step 1: Prepare Species-Aware Dataset & Label Taxonomy
- **Goal**: Ensure every training sample has both a `plant_type` label and a `disease_condition` label.
- **Actions**:
  1. Create `ml/plant_taxonomy.py` to derive normalized `(plant_type, disease_condition)` pairs:
     - Parse species from Hugging Face `class` names (e.g., `"Tomato Target Spot"` -> `plant="Tomato"`, `"Corn Rust"` -> `plant="Corn"`, `"Black Rot Of Grapes"` -> `plant="Grape"`, `"Citrus Greening"` -> `plant="Citrus"`).
     - Extract species mentions from paired `text` for generic `"Healthy"` or pest entries where available, and optionally merge species-tagged healthy/diseased classes from PlantVillage (`Tomato___healthy`, `Grape___healthy`, `Corn___healthy`, `Potato___healthy`, `Apple___healthy`) so healthy leaves reliably identify their plant species.
  2. Update [ml/data_pipeline.py](file:///d:/Plant/Plant-Disease-Detector/ml/data_pipeline.py) to preserve both `plant_label_index` and `disease_label_index` in the deduplicated 70% / 15% / 15% split and export `ml/plant_names.json` alongside [ml/class_names.json](file:///d:/Plant/Plant-Disease-Detector/ml/class_names.json).
- **Deliverable**: Dual-label dataset split + `ml/plant_names.json` and `ml/class_names.json`.

---

### Step 2: Upgrade Model to Dual-Head MobileNetV2 (Plant + Disease)
- **Goal**: Predict **Plant Species** and **Disease Condition** simultaneously from one `224 × 224 × 3` image.
- **Actions**:
  1. Update [ml/model.py](file:///d:/Plant/Plant-Disease-Detector/ml/model.py) to add `build_multitask_mobilenetv2_model(num_plants, num_diseases, ...)`:
     - Shared `MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")` backbone + `GlobalAveragePooling2D()` + `Dropout(0.25)`.
     - **Head A (`plant_prediction`)**: `Dense(num_plants, activation="softmax")`.
     - **Head B (`disease_prediction`)**: `Dense(num_diseases, activation="softmax")`.
     - Compile with `CategoricalCrossentropy` losses and `Adam`.
  2. Update [ml/train.py](file:///d:/Plant/Plant-Disease-Detector/ml/train.py) and [ml/evaluate.py](file:///d:/Plant/Plant-Disease-Detector/ml/evaluate.py) to train head + fine-tune top 25 backbone layers at `1e-5`, evaluate metrics for **both** plant and disease heads, and export `backend/models/plant_disease_model.keras`.
- **Deliverable**: Trained dual-head `.keras` model + evaluation metrics for both plant detection and disease detection.

---

### Step 3: Build Medicine & Purchase Link Knowledge Base
- **Goal**: Map every disease/pest class to structured medicines and reliable purchase links, while hiding medicines on healthy or low-confidence results.
- **Actions**:
  1. Extend [ml/extract_disease_info.py](file:///d:/Plant/Plant-Disease-Detector/ml/extract_disease_info.py) and [backend/app/disease_info.json](file:///d:/Plant/Plant-Disease-Detector/backend/app/disease_info.json) to add a `medicines` array to each diseased/pest class entry:
     ```json
     "medicines": [
       {
         "name": "Copper Oxychloride 50% WP Fungicide",
         "active_ingredient": "Copper Oxychloride",
         "category": "Protectant Fungicide",
         "usage_note": "Foliar spray per product label; observe pre-harvest interval.",
         "purchase_links": [
           { "store": "Amazon", "url": "https://www.amazon.in/s?k=Copper+Oxychloride+50+WP+fungicide" },
           { "store": "BigHaat", "url": "https://www.bighaat.com/search?q=Copper+Oxychloride" }
         ]
       }
     ]
     ```
  2. Generate storefront search-query URLs configurable via `STORE_REGION` in [backend/app/config.py](file:///d:/Plant/Plant-Disease-Detector/backend/app/config.py) so purchase links remain valid and region-appropriate.
  3. Set `"medicines": []` for `"Healthy"`, `"low_confidence"`, and `"unknown"` entries.
  4. Update [backend/app/services/advisory.py](file:///d:/Plant/Plant-Disease-Detector/backend/app/services/advisory.py) to return `medicines` **only** when `status` is `"Diseased"` or `"Pest Detected"` and `confidence >= CONFIDENCE_THRESHOLD` (`0.70`).
- **Deliverable**: Updated [backend/app/disease_info.json](file:///d:/Plant/Plant-Disease-Detector/backend/app/disease_info.json) and [backend/app/services/advisory.py](file:///d:/Plant/Plant-Disease-Detector/backend/app/services/advisory.py).

---

### Step 4: Add SQLite Database, User Authentication & History Storage (Backend)
- **Goal**: Persist user accounts and scan history securely in SQLite (`backend/data/plantcare.db`).
- **Actions**:
  1. Add auth & DB dependencies (`PyJWT`, `passlib[bcrypt]` or `bcrypt`) to [backend/requirements.txt](file:///d:/Plant/Plant-Disease-Detector/backend/requirements.txt), and add `DATABASE_PATH`, `JWT_SECRET_KEY`, `JWT_EXPIRE_MINUTES`, and `STORE_REGION` to [backend/app/config.py](file:///d:/Plant/Plant-Disease-Detector/backend/app/config.py) and [backend/.env.example](file:///d:/Plant/Plant-Disease-Detector/backend/.env.example).
  2. Create `backend/app/db.py` (initialized on FastAPI startup) with two SQLite tables:
     - `users`: `id`, `name`, `email` (unique), `password_hash`, `created_at`.
     - `prediction_history`: `id`, `user_id` (FK -> `users.id`), `filename`, `plant`, `plant_confidence`, `disease`, `predicted_class`, `status`, `confidence`, `severity`, `is_low_confidence`, `result_json` (full advisory + medicines snapshot), `image_thumbnail_b64` (small resized preview thumbnail or omitted if privacy setting disabled), `created_at`.
  3. Create `backend/app/services/auth.py` and `backend/app/api/auth_routes.py`:
     - `POST /api/auth/register` — Validate email/password, hash password with bcrypt/scrypt, create user, return JWT + user profile.
     - `POST /api/auth/login` — Verify credentials, return JWT (`access_token`, `token_type: "bearer"`) + user profile.
     - `GET /api/auth/me` — Validate Bearer token and return current user profile.
     - `get_optional_current_user` & `get_required_current_user` FastAPI dependencies.
  4. Create `backend/app/api/history_routes.py`:
     - `GET /api/history` — Return the authenticated user's past predictions ordered newest-first (with pagination `limit`, `offset`).
     - `GET /api/history/{record_id}` — Return a single saved scan owned by the user (404 if not owned/missing).
     - `DELETE /api/history/{record_id}` — Delete one scan owned by the user.
     - `DELETE /api/history` — Clear all scan history for the logged-in user.
- **Deliverable**: SQLite persistence, JWT auth endpoints, and user-scoped history API.

---

### Step 5: Wire Dual-Head Inference, Medicines & Auto-History into `/api/predict`
- **Goal**: Return plant name + confidence + medicines from `/api/predict` and automatically save results to `prediction_history` when the caller is logged in.
- **Actions**:
  1. Update [backend/app/services/detector.py](file:///d:/Plant/Plant-Disease-Detector/backend/app/services/detector.py):
     - Support dual-head `[plant_probs, disease_probs]` outputs (with single-head fallback).
     - Return `plant`, `plant_confidence`, `disease`, `confidence`, `status`, `is_low_confidence`, `medicines` (only when diseased/pest and `>= 70%`), and `disclaimer`.
  2. Update [backend/app/api/routes.py](file:///d:/Plant/Plant-Disease-Detector/backend/app/api/routes.py):
     - Add `PurchaseLink`, `MedicineRecommendation`, `plant_confidence`, `medicines`, and optional `history_id` to `PredictionResponse`.
     - Inject `current_user = Depends(get_optional_current_user)` into `POST /api/predict`:
       - If logged in, save the scan + resized preview thumbnail into `prediction_history` and return `history_id` in the response.
       - If not logged in, still allow screening without saving to history.
  3. Mount a persistent volume for `/workspace/backend/data` in [docker-compose.yml](file:///d:/Plant/Plant-Disease-Detector/docker-compose.yml).
- **Deliverable**: Unified `/api/predict` returning plant, disease, medicines, and auto-persisting history for logged-in users.

---

### Step 6: Update React Frontend (Login, Register, History Dashboard & Medicine Cards)
- **Goal**: Provide seamless login/signup, show scan history after login, and render plant detection + medicines + purchase links.
- **Actions**:
  1. Add auth & history helpers to [frontend/src/services/api.js](file:///d:/Plant/Plant-Disease-Detector/frontend/src/services/api.js):
     - Store JWT in `localStorage` (`plantcare_token`), automatically attach `Authorization: Bearer <token>` on `/api/predict` and `/api/history` calls, and handle `401 Unauthorized` by clearing stale sessions.
     - Add `registerUser`, `loginUser`, `fetchCurrentUser`, `fetchHistory`, `deleteHistoryItem`, `clearHistory`.
  2. Update [frontend/src/components/Header.jsx](file:///d:/Plant/Plant-Disease-Detector/frontend/src/components/Header.jsx):
     - Keep the live API health badge.
     - Show `Login / Register` button when signed out, and show the user's name/email, navigation tabs (`Diagnose` / `History`), and `Logout` button once logged in.
  3. Create `frontend/src/components/AuthModal.jsx` (or inline Auth view):
     - Clean Sign In / Create Account tabs with email & password validation, loading state, and inline error alerts.
     - Immediately after successful login/registration, switch or unlock the user's **Scan History** view.
  4. Create `frontend/src/components/PredictionHistory.jsx`:
     - Displayed after login (both as a dedicated `History` view/tab and a recent-scans summary).
     - Lists saved scans with thumbnail, timestamp, detected **Plant Type**, **Disease/Status** badge, **Confidence %**, and expandable **Medicines & Purchase Links**.
     - Includes `View Details`, `Delete`, and `Clear All History` buttons.
  5. Update [frontend/src/components/PredictionResult.jsx](file:///d:/Plant/Plant-Disease-Detector/frontend/src/components/PredictionResult.jsx) and [frontend/src/App.jsx](file:///d:/Plant/Plant-Disease-Detector/frontend/src/App.jsx):
     - Render **Detected Plant Type** (`result.plant`) + `result.plant_confidence`.
     - Render **Recommended Medicines & Purchase Links** cards (`target="_blank" rel="noopener noreferrer"`) when `result.medicines?.length > 0`; show `"No medicines required"` for healthy leaves and suppress purchase links on `< 70%` low-confidence scans.
     - Refresh the history list automatically whenever a logged-in user runs a new diagnosis.
  6. Update [frontend/src/App.css](file:///d:/Plant/Plant-Disease-Detector/frontend/src/App.css) for responsive auth forms, history cards, and medicine purchase buttons, and rebuild `frontend/dist/` via `npm run build`.
- **Deliverable**: Full authenticated UI with post-login scan history, plant detection, and medicine purchase cards.

---

### Step 7: Add Localization in Gujarati (`gu`) & Hindi (`hi`)
- **Goal**: Make the entire application — UI controls, diagnosis outputs, symptoms, treatments, medicine notes, and disclaimers — accessible in **English (`en`)**, **Gujarati (`gu`)**, and **Hindi (`hi`)**.
- **Actions**:
  1. **Localized Knowledge Base ([backend/app/disease_info.json](file:///d:/Plant/Plant-Disease-Detector/backend/app/disease_info.json) & [backend/app/services/advisory.py](file:///d:/Plant/Plant-Disease-Detector/backend/app/services/advisory.py))**:
     - Add a `translations` map (`"gu"` and `"hi"`) to every class entry, `low_confidence`/`unknown` fallbacks, medicine `usage_note`/`category`, and the agricultural `disclaimer` in [backend/app/disease_info.json](file:///d:/Plant/Plant-Disease-Detector/backend/app/disease_info.json).
     - Update `get_disease_advisory(class_name, confidence, lang="en")` in [backend/app/services/advisory.py](file:///d:/Plant/Plant-Disease-Detector/backend/app/services/advisory.py) to return translated `plant`, `disease`, `description`, `visual_symptoms`, `recommendations`, and medicine notes when `lang` is `"gu"` or `"hi"` (with safe fallback to `"en"` for unsupported language codes), while preserving canonical `predicted_class`, `status`, and `severity` codes.
     - Accept optional `?lang=en|gu|hi` query parameter (or `Accept-Language` header) on `POST /api/predict` and `GET /api/supported-plants` in [backend/app/api/routes.py](file:///d:/Plant/Plant-Disease-Detector/backend/app/api/routes.py).
  2. **Frontend i18n Dictionaries & Switcher**:
     - Create `frontend/src/i18n/en.json`, `frontend/src/i18n/gu.json` (ગુજરાતી), and `frontend/src/i18n/hi.json` (हिन्दी) covering all UI strings: header, navigation tabs (`Diagnose`, `History`), Login/Register forms, upload dropzone, loading states, status/severity badges, confidence labels, medicine cards, buy buttons, `< 70%` uncertainty warnings, history controls, and disclaimer.
     - Create `frontend/src/i18n/LanguageContext.jsx` (`useLanguage()` / `t(key)`) persisted in `localStorage` (`plantcare_lang`), updating `document.documentElement.lang`.
     - Add a clean `EN | ગુજરાતી | हिन्दी` language selector in [frontend/src/components/Header.jsx](file:///d:/Plant/Plant-Disease-Detector/frontend/src/components/Header.jsx).
     - Update [frontend/src/services/api.js](file:///d:/Plant/Plant-Disease-Detector/frontend/src/services/api.js) to pass `lang` on `/api/predict` and `/api/supported-plants`, and ensure Gujarati/Devanagari fonts (`Noto Sans Gujarati`, `Noto Sans Devanagari`) render crisply in [frontend/index.html](file:///d:/Plant/Plant-Disease-Detector/frontend/index.html) and [frontend/src/App.css](file:///d:/Plant/Plant-Disease-Detector/frontend/src/App.css).
- **Deliverable**: Full English, Gujarati, and Hindi experience across UI and diagnostic/treatment advisories.

---

### Step 8: Automated Tests & End-to-End Verification
- **Goal**: Verify plant detection, medicine links, authentication isolation, scan history, and Gujarati/Hindi localization end-to-end.
- **Actions**:
  1. Extend `ml/tests/` and [backend/tests/test_api_integration.py](file:///d:/Plant/Plant-Disease-Detector/backend/tests/test_api_integration.py) to verify:
     - Dual-head model outputs valid `plant` and `disease` probabilities.
     - `POST /api/predict` returns `plant`, `plant_confidence`, and non-empty `medicines` with valid `https://` `purchase_links` on diseased leaves, and `medicines: []` on `Healthy` or `< 70%` low-confidence predictions.
     - `POST /api/predict?lang=gu` and `?lang=hi` return localized Gujarati/Hindi advisories, and unsupported `?lang=fr` falls back safely to English.
     - Auth flow (`register`, `login`, duplicate email rejection, invalid password `401`, `/api/auth/me`).
     - History isolation (User A cannot read or delete User B's history records; logged-in `/api/predict` auto-saves to `/api/history`; `DELETE /api/history/{id}` and `DELETE /api/history` work cleanly).
  2. Run `npm run build` in `frontend/` and verify the live workflow (switch language EN/GU/HI -> register/login -> upload leaf -> view localized plant + disease + medicines/links -> view saved scan in History) at `http://localhost:5173/`.
- **Deliverable**: All unit and integration tests passing and live app verified.
