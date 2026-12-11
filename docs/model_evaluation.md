# PlantCare AI — Model Evaluation Report

- **Dataset Scope**: Hugging Face Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified (max_samples=1500, top_classes=8, unique_samples=927)
- **Test Samples**: 140
- **Classes Evaluated**: 8
- **Overall Test Accuracy**: **97.14%** (PRD/Guide Target: ≥ 90.00% — MET)
- **Macro Avg (Precision / Recall / F1)**: 0.9594 / 0.9510 / 0.9497
- **Weighted Avg (Precision / Recall / F1)**: 0.9749 / 0.9714 / 0.9704

## Per-Class Metrics

| Class | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| Black Rot Of Grapes | 1.0000 | 1.0000 | 1.0000 | 14 |
| Citrus Greening | 1.0000 | 1.0000 | 1.0000 | 67 |
| Corn Rust | 0.8333 | 1.0000 | 0.9091 | 5 |
| Healthy | 0.8421 | 0.9412 | 0.8889 | 17 |
| Leaf Blight Of Grape | 1.0000 | 1.0000 | 1.0000 | 14 |
| Lycorma Delicatula | 1.0000 | 1.0000 | 1.0000 | 7 |
| Tomato Spot Blight | 1.0000 | 1.0000 | 1.0000 | 7 |
| Tomato Target Spot | 1.0000 | 0.6667 | 0.8000 | 9 |

## Top Confused Pairs

| True Class | Predicted Class | Count |
| :--- | :--- | ---: |
| Tomato Target Spot | Healthy | 3 |
| Healthy | Corn Rust | 1 |
