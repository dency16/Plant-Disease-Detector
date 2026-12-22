# PlantCare AI — Model Evaluation Report

- **Dataset Scope**: Hugging Face Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified (max_samples=1500, top_classes=8, unique_samples=927)
- **Test Samples**: 140
- **Disease Classes Evaluated**: 8
- **Overall Disease Test Accuracy**: **97.86%** (PRD/Guide Target: ≥ 90.00% — MET)
- **Macro Avg (Precision / Recall / F1)**: 0.9812 / 0.9583 / 0.9649
- **Weighted Avg (Precision / Recall / F1)**: 0.9818 / 0.9786 / 0.9773
- **Plant Species Test Accuracy** (116 labeled species samples, 4 species): **100.00%**

## Per-Class Disease Metrics

| Class | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| Black Rot Of Grapes | 1.0000 | 1.0000 | 1.0000 | 14 |
| Citrus Greening | 1.0000 | 1.0000 | 1.0000 | 67 |
| Corn Rust | 1.0000 | 1.0000 | 1.0000 | 5 |
| Healthy | 0.8500 | 1.0000 | 0.9189 | 17 |
| Leaf Blight Of Grape | 1.0000 | 1.0000 | 1.0000 | 14 |
| Lycorma Delicatula | 1.0000 | 1.0000 | 1.0000 | 7 |
| Tomato Spot Blight | 1.0000 | 1.0000 | 1.0000 | 7 |
| Tomato Target Spot | 1.0000 | 0.6667 | 0.8000 | 9 |

## Per-Species Plant Metrics

| Plant Species | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| Citrus | 1.0000 | 1.0000 | 1.0000 | 67 |
| Corn | 1.0000 | 1.0000 | 1.0000 | 5 |
| Grape | 1.0000 | 1.0000 | 1.0000 | 28 |
| Tomato | 1.0000 | 1.0000 | 1.0000 | 16 |

## Top Confused Disease Pairs

| True Class | Predicted Class | Count |
| :--- | :--- | ---: |
| Tomato Target Spot | Healthy | 3 |
