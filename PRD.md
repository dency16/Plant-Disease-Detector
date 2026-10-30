# PlantCare AI
## Product Requirements Document & Step-by-Step Development Plan

---

### Project Concept
An AI-powered web application that analyzes uploaded plant-leaf photographs, predicts a supported healthy or disease class, displays a model confidence score, and provides general educational guidance.

- **Project type**: AI / Machine Learning + Web Development
- **Recommended stack**: React • Python • FastAPI • TensorFlow/Keras
- **Estimated MVP timeline**: 25 working days (planning estimate)

---

## Document Overview
This document defines the product goals, user requirements, system design, dataset strategy, AI model approach, API contract, implementation roadmap, testing, security, deployment, and final deliverables for PlantCare AI.

| Document Field | Description |
| :--- | :--- |
| **Product name** | PlantCare AI |
| **Document type** | Product Requirements Document (PRD) and development plan |
| **Primary users** | Farmers and growers, students and researchers, home gardeners |
| **Primary capability**| Image-based screening for supported plant leaf conditions |
| **MVP outcome** | A working website connected to a trained and evaluated image-classification model |
| **Important limitation**| Predictions are not confirmed diagnoses and may be incorrect. |

---

## Contents
1. [Executive Summary](#1-executive-summary)
2. [Product Vision and Objectives](#2-product-vision-and-objectives)
3. [Functional and Non-Functional Requirements](#3-functional-and-non-functional-requirements)
4. [Recommended Technology Stack](#4-recommended-technology-stack)
5. [Dataset Requirements and Preparation](#5-dataset-requirements-and-preparation)
6. [AI Model Requirements](#6-ai-model-requirements)
7. [Website UI/UX Requirements](#7-website-uiux-requirements)
8. [System Architecture and Data Flow](#8-system-architecture-and-data-flow)
9. [Project Folder Structure](#9-project-folder-structure)
10. [Step-by-Step Development Roadmap](#10-step-by-step-development-roadmap)
11. [Testing and Acceptance Criteria](#11-testing-and-acceptance-criteria)
12. [Security, Privacy, and Reliability](#12-security-privacy-and-reliability)
13. [Deployment Plan](#13-deployment-plan)
14. [Risks and Mitigation](#14-risks-and-mitigation)
15. [Future Enhancements](#15-future-enhancements)
16. [Final Deliverables](#16-final-deliverables)
17. [First Actions and Reference Links](#17-first-actions-and-reference-links)

---

## 1. Executive Summary
Plant diseases can reduce crop quality and productivity. Identifying possible symptoms early can help growers decide when to seek further advice. PlantCare AI combines computer vision, machine learning, and web technologies to provide a simple image-based screening tool.

A user uploads a leaf image, the application validates it, and a trained model predicts one of its supported classes. The results page shows the predicted condition, confidence score, typical symptoms, and general next steps.

> [!WARNING]
> **Product limitation**: The application is an educational screening tool, not a substitute for a laboratory diagnosis or an agricultural expert. Performance may be weaker for unfamiliar plants, poor-quality images, mixed infections, or conditions absent from the training data.

---

## 2. Product Vision and Objectives

### 2.1 Vision
Create an accessible, responsive AI-powered website that helps users screen plant leaf images for common diseases and understand possible next steps.

### 2.2 Objectives
- Build an end-to-end AI application, not only a machine-learning notebook.
- Train and evaluate a model using a labeled plant-disease image dataset.
- Develop a responsive, user-friendly website.
- Display predictions and model confidence transparently.
- Provide disease information and general prevention guidance.
- Deploy a working demonstration suitable for an internship portfolio.
- Document the dataset, architecture, model performance, limitations, and future improvements.

### 2.3 Target Users
| User Group | Need |
| :--- | :--- |
| **Farmers and growers** | An initial indication of a possible crop disease from a leaf photo. |
| **Students and researchers** | A practical project for learning computer vision and image classification. |
| **Gardeners and plant enthusiasts** | An easy way to screen leaves and explore potential plant-health issues. |

### 2.4 Scope
The MVP should support a manageable set of plant and disease classes. Expand the class list only after the complete upload-to-prediction workflow works reliably.

---

## 3. Functional and Non-Functional Requirements

### 3.1 Functional Requirements
| ID | Feature | Requirement | Priority |
| :--- | :--- | :--- | :--- |
| **FR-01** | Home page | Introduce PlantCare AI and explain its purpose. | Must |
| **FR-02** | Image upload | Accept supported JPG, JPEG, and PNG images. | Must |
| **FR-03** | Image preview | Show selected image before analysis. | Must |
| **FR-04** | Validation | Reject invalid, oversized, or unreadable images. | Must |
| **FR-05** | AI prediction | Classify an image into supported model classes. | Must |
| **FR-06** | Result page | Show predicted class and confidence score. | Must |
| **FR-07** | Disease information | Explain typical symptoms and the predicted condition. | Must |
| **FR-08** | Recommendations | Show general prevention and care guidance. | Must |
| **FR-09** | Retry | Allow the user to analyze another image. | Must |
| **FR-10** | Responsive design | Support desktop, tablet, and mobile. | Must |
| **FR-11** | Prediction history | Store and view prior results. | Should |
| **FR-12** | Educational library | Browse supported plants and diseases. | Should |
| **FR-13** | Explainability | Optionally highlight image regions influencing a prediction. | Could |
| **FR-14** | User accounts | Save history across sessions. | Could |

*Priority definitions: Must = required for the initial working version; Should = valuable improvement; Could = optional enhancement.*

### 3.2 Non-Functional Requirements
- **Performance**: Aim for a prediction response within 3 seconds under typical conditions after model loading, subject to hardware and hosting.
- **Usability**: A first-time user should be able to upload an image and understand the result without technical knowledge.
- **Reliability**: Invalid files and server errors must produce clear messages rather than crash the application.
- **Security**: Validate file content, enforce upload limits, and avoid trusting uploaded files.
- **Privacy**: Do not retain uploaded photos unless users are informed and retention is necessary.
- **Maintainability**: Keep frontend, backend, model, and disease information separate.
- **Accessibility**: Use readable contrast, descriptive labels, keyboard navigation, and useful error messages.
- **Transparency**: Explain that confidence is a model score, not a guarantee of correctness.

---

## 4. Recommended Technology Stack

| Technology | Purpose | Why It Is Recommended |
| :--- | :--- | :--- |
| **Python** | Backend and ML language | Image processing, inference, validation, and API logic. |
| **TensorFlow / Keras** | AI model development | Train and evaluate the image classifier. |
| **React + CSS** | Frontend | Build upload, preview, loading, result, and responsive UI. |
| **FastAPI** | Backend API | Connect frontend to the model through HTTP endpoints. |
| **Google Colab** | Training environment | Run experiments and use available GPU resources when enabled. |
| **NumPy + Pillow** | Image / numerical processing | Array operations and image decoding/resizing. |
| **Matplotlib + scikit-learn**| Evaluation | Charts, metrics, and confusion matrix. |
| **Git + GitHub** | Version control | Track code and publish the project portfolio. |
| **SQLite (optional)** | Prediction history | Store history if that feature is implemented. |

*Alternative*: Use HTML, CSS, and JavaScript instead of React for a simpler frontend. The Python AI backend can remain the same.

---

## 5. Dataset Requirements and Preparation

### 5.1 Project Dataset: Hugging Face Image-Text Pairs
The primary dataset selected for this project is:
- **Hugging Face Repository**: [`Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified`](https://huggingface.co/datasets/Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified)
- **Modality**: Multimodal Image-Text Pairs + Classification Labels
- **Advantages**:
  - Provides leaf images with paired diagnostic, symptom, and remediation descriptions.
  - Enables both visual classification (predicting the condition) and structured advisory generation (symptoms, treatment, prevention).
  - Can be streamed or downloaded directly in Python using the Hugging Face `datasets` library:
    ```python
    from datasets import load_dataset
    dataset = load_dataset("Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified")
    ```

### 5.2 Complementary & Reference Datasets
- **PlantVillage**: https://github.com/spMohanty/PlantVillage-Dataset (contains ~54,000 images across 14 crop species and 38 classes).
- **TensorFlow Datasets**: https://www.tensorflow.org/datasets/catalog/plant_village

### 5.2 Example Dataset Structure
```text
plant_disease_project/
└── dataset/
    ├── train/
    │   ├── Tomato___healthy/
    │   ├── Tomato___Early_blight/
    │   ├── Tomato___Late_blight/
    │   └── Potato___Early_blight/
    ├── val/
    │   └── ...
    └── test/
        └── ...
```
*The folder names are illustrative. Use only classes that actually exist in your selected dataset.*

### 5.3 Data Preparation Steps
- Download the dataset and review its license and permitted usage.
- Count images in every class.
- Check unreadable files, duplicate images, and incorrect labels.
- Split into training, validation, and testing sets. A starting ratio is 70%, 15%, and 15%, where feasible.
- Prevent duplicate or closely related images from leaking across splits.
- Resize images to a consistent input size, initially 224 × 224 pixels.
- Normalize pixels using the preprocessing required by the selected model.
- Apply reasonable augmentation to training images only.
- Plot sample images and class distributions to identify imbalance.

> [!CAUTION]
> **Dataset caution**: PlantVillage is useful for a first prototype, but controlled images do not prove reliable performance on real field photos. Evaluate separately sourced, real-world images before making broader claims.

---

## 6. AI Model Requirements

### 6.1 Recommended Approach: Transfer Learning
Start with a pretrained image-classification architecture such as **MobileNetV2**. Add a classification head for the selected plant-condition classes, train that head, and optionally fine-tune some pretrained layers. Transfer learning can reduce training time and the amount of data needed compared with training a large model from scratch.

*Official tutorial*: https://www.tensorflow.org/tutorials/images/transfer_learning

### 6.2 Model Training Process
- Load and inspect labeled images.
- Build training, validation, and test datasets.
- Load a pretrained MobileNetV2 feature extractor.
- Freeze the pretrained base and train a new classification head.
- Monitor validation loss and accuracy.
- Use early stopping and save the best checkpoint.
- Fine-tune selected layers if useful.
- Evaluate the final model once on the held-out test set.
- Export the model and class-label mapping.
- Use the exact same model and preprocessing pipeline in the API.

### 6.3 Evaluation Metrics
| Metric | Purpose |
| :--- | :--- |
| **Accuracy** | Overall proportion of correct predictions. |
| **Precision** | How often predictions for a class are correct. |
| **Recall** | How many examples of a class are detected. |
| **F1-score** | Balances precision and recall. |
| **Confusion matrix** | Shows which classes are confused with one another. |
| **Per-class metrics** | Shows whether the model performs poorly on specific classes. |

*Initial engineering target*: e.g., 90% or higher test accuracy on a clean held-out dataset. This is a goal, not a promised result or sufficient proof of real-world reliability. Report actual metrics, including per-class performance.

### 6.4 Confidence and Unknown Images
Display a confidence score for the predicted class, but explain that a high score does not guarantee correctness. If an image is not recognizable as a supported leaf or confidence falls below a threshold established during validation, ask the user to try a clearer image or seek expert advice.

A classifier trained only on known classes may confidently assign an unfamiliar image to one of them. Confidence thresholds alone are not a reliable unknown-image detector; test out-of-distribution images explicitly.

---

## 7. Website UI/UX Requirements
Use a clean green-and-white theme, readable typography, rounded cards, clear icons, and a simple upload workflow.

| Page | Required Content |
| :--- | :--- |
| **Home** | Hero section, brief purpose, prominent Detect Plant Disease button, supported crops, three-step guide. |
| **Disease Detection** | Drag-and-drop area, file selector, preview, supported formats, Analyze Leaf button. |
| **Prediction Results**| Uploaded image, predicted condition, confidence score, symptoms, general care guidance, analyze-another button. |
| **Disease Library** | Educational information for supported conditions, symptoms, and general prevention. |
| **About Project** | Purpose, technology stack, limitations, and project information. |
| **Contact** | Optional contact information or feedback form. |

### 7.1 Navigation
`Home` • `Detect Disease` • `Disease Library` • `About Project` • `Contact`. Login and Prediction History can be added later; accounts should not be required to try the initial detector.

### 7.2 Illustrative Prediction Result
| Field | Example (placeholder only) |
| :--- | :--- |
| **Predicted class** | Tomato — Late Blight |
| **Confidence score** | 92% (illustrative, not actual model output) |
| **Possible symptoms** | Irregular dark lesions on leaves; symptoms vary with conditions. |
| **General next steps** | Inspect nearby plants, avoid relying on one image, and seek agricultural advice if symptoms persist. |

Clearly state that the prediction is not a confirmed diagnosis and that locally appropriate agricultural guidance should be followed.

### 7.3 UI States
- **Initial**: no image selected.
- **Image selected**: preview visible.
- **Loading**: show “Analyzing leaf…” and a spinner.
- **Success**: display prediction and supporting information.
- **Low confidence**: request a clearer image or expert review.
- **Invalid upload**: display a useful validation message.
- **Server failure**: explain that analysis failed and offer retry.
- **Mobile layout**: controls remain usable on narrow screens.

---

## 8. System Architecture and Data Flow

| Layer | Responsibilities |
| :--- | :--- |
| **Frontend — React + CSS** | Upload, preview, results, disease library, loading and error states. |
| **Backend — Python + FastAPI** | Validation, preprocessing, inference, response formatting, API endpoints. |
| **AI model — TensorFlow/Keras** | Feature extraction and classification into supported classes. |
| **Disease information** | Reviewed general information mapped to each supported class. |
| **Optional database — SQLite** | Prediction history, if implemented with appropriate privacy controls. |

### 8.1 Data Flow
1. The user selects a leaf image in the React frontend.
2. React sends the image as a multipart file upload.
3. FastAPI checks the file and safely decodes the image.
4. The backend applies the exact preprocessing used during training.
5. The model generates class scores.
6. The backend maps the predicted class to a label and supporting information.
7. FastAPI returns a structured JSON response.
8. React displays the result or an appropriate error.

### 8.2 API Design
| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Basic service status. |
| `GET` | `/health` | Health-check endpoint. |
| `GET` | `/api/classes` | List supported plant-condition classes. |
| `POST` | `/api/predict` | Analyze an uploaded image. |
| `GET` | `/api/diseases/{class_name}` | Retrieve disease information. |

### 8.3 Example API Response Schema
```json
{
  "success": true,
  "prediction": {
    "plant": "Tomato",
    "condition": "Late blight",
    "class_name": "Tomato___Late_blight",
    "confidence": 0.92
  },
  "advisory": {
    "summary": "Possible late blight symptoms",
    "recommendation": "Inspect affected plants and seek expert confirmation if symptoms persist."
  },
  "disclaimer": "AI screening result; not a confirmed diagnosis."
}
```
*This is a proposed schema. In the real application, condition and score must come from the model, and the advisory must be selected from reviewed information for that class.*

---

## 9. Recommended Project Folder Structure

```text
plantcare-ai/
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Navbar.jsx
│   │   │   ├── ImageUploader.jsx
│   │   │   ├── ImagePreview.jsx
│   │   │   ├── PredictionCard.jsx
│   │   │   └── LoadingSpinner.jsx
│   │   ├── pages/
│   │   │   ├── Home.jsx
│   │   │   ├── Detect.jsx
│   │   │   ├── Results.jsx
│   │   │   ├── DiseaseLibrary.jsx
│   │   │   └── About.jsx
│   │   ├── services/api.js
│   │   ├── App.jsx
│   │   └── main.jsx
│   └── package.json
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── routes.py
│   │   ├── predictor.py
│   │   ├── image_utils.py
│   │   ├── schemas.py
│   │   └── disease_info.json
│   ├── models/plant_disease_model.keras
│   ├── tests/
│   └── requirements.txt
├── ml/
│   ├── notebooks/plant_disease_training.ipynb
│   ├── train.py
│   ├── evaluate.py
│   └── class_names.json
├── docs/
│   ├── PRD.md
│   ├── model_evaluation.md
│   └── user_guide.md
├── .gitignore
└── README.md
```
*Keep the dataset outside the source repository or download it through a controlled setup process. Avoid committing large datasets, private uploads, secrets, or unnecessary model artifacts.*

---

## 10. Step-by-Step Development Roadmap

### Phase 1 — Research and project setup (Days 1–2)
- Finalize first supported crops and disease classes.
- Read dataset documentation and check licensing.
- Create project folders and Git repository.
- Set up Python, Node.js, and a virtual environment.
- Write initial README and project requirements.
- **Deliverable**: Project skeleton and confirmed scope.

### Phase 2 — Dataset preparation and exploration (Days 3–5)
- Download the dataset.
- Inspect image quality and class counts.
- Remove corrupt files and investigate duplicates.
- Create leakage-resistant train, validation, and test splits.
- Plot sample images and class-distribution charts.
- **Deliverable**: Documented, ready-to-train dataset.

### Phase 3 — AI model development (Days 6–10)
- Train a baseline CNN or transfer-learning classifier.
- Use MobileNetV2 as the first recommended model.
- Track training and validation metrics.
- Tune the model and assess per-class errors.
- Save the model and exact class mapping.
- **Deliverable**: Evaluated model artifact and results.

### Phase 4 — Python API development (Days 11–13)
- Load the saved model once when the service starts.
- Implement `/health`, `/api/classes`, and `/api/predict`.
- Add image validation and preprocessing.
- Return prediction, confidence, and reviewed advisory information.
- Test the API before connecting the frontend.
- **Deliverable**: Working prediction API.

### Phase 5 — Frontend development (Days 14–18)
- Build homepage and navigation.
- Implement upload, preview, and image validation.
- Connect React to the prediction API.
- Design loading, success, low-confidence, and error states.
- Make the website responsive.
- **Deliverable**: Complete user-facing website.

### Phase 6 — Integration and testing (Days 19–21)
- Test healthy and diseased sample images.
- Test invalid uploads and unsupported images.
- Check model loading, prediction latency, and API failures.
- Verify class labels and advice match the prediction.
- Evaluate real-world photos separately from training data.
- **Deliverable**: Tested release candidate.

### Phase 7 — Deployment and documentation (Days 22–25)
- Deploy the frontend and backend.
- Configure environment variables and production settings.
- Add setup instructions, screenshots, and demo examples.
- Document model performance and limitations.
- Prepare an internship presentation and demonstration.
- **Deliverable**: Deployed portfolio-ready project.

*Estimated duration is 25 working days, assuming a consistent development schedule. Training, downloads, debugging, and deployment can extend the schedule.*

---

## 11. Testing and Acceptance Criteria

| Test Case | Expected Result |
| :--- | :--- |
| **Upload valid leaf image** | Image preview appears. |
| **Click Analyze** | Backend receives image and returns a prediction. |
| **Upload supported PNG/JPEG** | Image is processed successfully. |
| **Upload text renamed as .jpg**| Rejected after content validation. |
| **Upload corrupted image** | Clear error message appears. |
| **Upload oversized image** | Request is rejected safely. |
| **Upload unfamiliar plant** | Result is not presented as a confirmed diagnosis. |
| **Low model confidence** | Uncertainty message and next steps appear. |
| **API unavailable** | User sees an error and can retry. |
| **Open on mobile** | Layout and controls remain usable. |
| **Prediction label returned** | Correct disease information is displayed. |
| **Repeat same inference** | Results are consistent under deterministic inference settings. |

### 11.1 Definition of Done
- [ ] The trained model is saved and can be loaded by the backend.
- [ ] The held-out test evaluation has been documented.
- [ ] The frontend communicates with the API.
- [ ] Users can upload an image and receive a result.
- [ ] Predictions include an appropriate uncertainty message.
- [ ] Invalid files are rejected safely.
- [ ] Disease information matches the predicted class.
- [ ] The website works on desktop and mobile.
- [ ] Setup instructions and limitations are documented.
- [ ] The deployed environment has been tested if deployment is in scope.

---

## 12. Security, Privacy, and Reliability

### 12.1 File Upload Security
- Allow only explicitly supported image formats.
- Check actual file content rather than relying only on filename extensions.
- Set upload-size and image-dimension limits.
- Decode images using a maintained image-processing library.
- Reject malformed files and avoid trusting uploaded metadata.

### 12.2 Privacy
- Process images temporarily by default.
- Do not store photos or location data unnecessarily.
- If history is implemented, explain what is stored and how users can delete it.

### 12.3 AI Reliability
- Store the class-label mapping alongside the model.
- Use identical preprocessing during training and inference.
- Do not silently map unknown labels to arbitrary diseases.
- Log technical errors without exposing sensitive information.
- Keep disease guidance reviewed, general, and consistent with supported classes.

### 12.4 Deployment Reliability
- Keep credentials and secret configuration out of the source repository.
- Use HTTPS and restrict cross-origin requests to the actual frontend origin.
- Load the model once per application worker rather than once per image request.
- Monitor memory usage, latency, and failed predictions.

---

## 13. Deployment Plan

| Component | Deployment Requirement |
| :--- | :--- |
| **Frontend** | Host the React production build on a static website hosting service. |
| **Backend** | Deploy FastAPI on a Python-compatible host with enough RAM and disk for TensorFlow and the model. |
| **Source code**| Maintain code and documentation in GitHub; keep large artifacts out of Git when appropriate. |

### 13.1 Deployment Checklist
- Train and save the final model.
- Test the API locally.
- Build the React frontend.
- Configure the frontend API URL.
- Configure backend environment variables and CORS.
- Deploy both services.
- Test upload and prediction on the public website.
- Check hosting limits, model startup time, and cold starts.
- Document how to reproduce the deployment.

*Free hosting tiers may have sleeping services, memory limits, or storage restrictions. Check current hosting requirements before selecting a provider.*

---

## 14. Risks and Mitigation

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| **Model overfits training images** | Poor performance on new images | Use separate evaluation data and regularization. |
| **Similar diseases are confused** | Incorrect predicted class | Inspect confusion matrix and improve difficult classes. |
| **Lab images differ from field images** | Reduced real-world accuracy | Test on independently collected field photographs. |
| **Unsupported images get confident predictions** | Misleading results | Test out-of-distribution inputs and communicate uncertainty. |
| **Training takes too long** | Project delays | Start with transfer learning and use a suitable GPU environment. |
| **API runs out of memory** | Service failure | Choose a compatible host and monitor memory. |
| **Dataset license is misunderstood** | Usage restrictions | Verify the exact source, version, and license. |
| **Incorrect treatment advice** | Potential crop damage | Use reviewed educational guidance and avoid unsupported prescriptions. |

---

## 15. Future Enhancements
- **Multiple crop support**: expand supported plant species.
- **Gujarati and Hindi interface**: improve accessibility for local growers.
- **Prediction history**: compare previous results.
- **Grad-CAM visualization**: highlight image regions influencing the model.
- **Field-image training**: improve evaluation and adaptation to real-world conditions.
- **Weather and crop context**: add context without treating it as proof of disease.
- **Expert consultation**: allow users to share results with agricultural professionals.
- **Progressive Web App**: make the website installable on supported phones.
- **Offline inference**: explore a smaller model for supported mobile devices.

*Implement these only after the MVP upload, prediction, and evaluation pipeline is working reliably.*

---

## 16. Final Project Deliverables
- [ ] Detailed PRD and system architecture
- [ ] Prepared and documented dataset
- [ ] Model training notebook and training script
- [ ] Saved trained AI model and class-label mapping
- [ ] Evaluation report with accuracy, precision, recall, F1-score, and confusion matrix
- [ ] React frontend and Python FastAPI backend
- [ ] Disease information database or JSON file
- [ ] Test cases and test results
- [ ] Deployment configuration and setup guide
- [ ] GitHub repository, README, screenshots, and internship presentation

---

## 17. What to Do First
1. **Set up the environment**: install Python, Node.js, Git, and a code editor such as VS Code. Use Google Colab for training if local hardware is limited.
2. **Download the dataset**: start with PlantVillage and verify labels, class counts, and licensing.
3. **Build a baseline AI model**: train a MobileNetV2 classifier and evaluate it on data not used for training.
4. **Create the prediction API**: ensure the saved model can analyze a single uploaded image before building the full frontend.
5. **Build the website**: connect the upload page to the API and display actual model output.
6. **Test, deploy, and document**: test normal and unsupported images, report actual performance, and publish a working demonstration.

> [!TIP]
> **Recommended starting scope**: Begin with a limited set of tomato and potato classes if you want a manageable first model. Expand to more classes only after the end-to-end website works. Keep the class mapping consistent throughout training, backend inference, and the UI.

### Reference Links
- PlantVillage dataset repository: https://github.com/spMohanty/PlantVillage-Dataset
- TensorFlow Datasets: PlantVillage: https://www.tensorflow.org/datasets/catalog/plant_village
- TensorFlow transfer-learning tutorial: https://www.tensorflow.org/tutorials/images/transfer_learning
- FastAPI documentation: https://fastapi.tiangolo.com/
- React documentation: https://react.dev/

