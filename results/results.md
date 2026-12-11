# Evaluation Results (Held-Out Test Set, N = 2722)

> **Note:** Severity ground truth is an HSV color-ratio pseudo-label (`S > 60, V > 40, Green H in [32, 90]`), not expert agronomic scoring.

## 1. Dual-Output vs Single-Task Baseline

Both models used identical ResNet-50 (`IMAGENET1K_V2`) backbones, splits (`seed=42`), augmentations, Stage 1 (`lr=1e-3`, 15 epochs) and Stage 2 (`lr=1e-5`, 10 epochs) schedules.

| Model | Test Accuracy | Macro F1 | Weighted F1 | Severity MAE (0-10) | Severity RMSE | Severity R2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dual-Output ResNet-50** | **97.39%** | **0.9675** | **0.9739** | **0.3877** | **0.6372** | **0.8824** |
| Single-Task ResNet-50 (disease only) | 97.72% | 0.9720 | 0.9772 | N/A | N/A | N/A |
| Difference (Dual - Single) | -0.33 pp | -0.0045 | -0.0033 | — | — | — |

## 2. Per-Class Classification Metrics (Dual-Output)

| Class | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| `Bacterial_spot` | 0.9904 | 0.9687 | 0.9794 | 319 |
| `Early_blight` | 0.9257 | 0.9133 | 0.9195 | 150 |
| `Late_blight` | 0.9820 | 0.9579 | 0.9698 | 285 |
| `Leaf_Mold` | 0.9857 | 0.9650 | 0.9753 | 143 |
| `Septoria_leaf_spot` | 0.9883 | 0.9549 | 0.9713 | 266 |
| `Spider_mites_Two-spotted_spider_mite` | 0.9423 | 0.9761 | 0.9589 | 251 |
| `Target_Spot` | 0.9398 | 0.9621 | 0.9508 | 211 |
| `Tomato_Yellow_Leaf_Curl_Virus` | 0.9864 | 0.9963 | 0.9913 | 803 |
| `Tomato_mosaic_virus` | 0.9649 | 0.9821 | 0.9735 | 56 |
| `healthy` | 0.9753 | 0.9958 | 0.9854 | 238 |

![Confusion Matrix](confusion_matrix.png)

## 3. Severity Regression

- **MAE:** `0.3877` (on 0–10 scale)
- **RMSE:** `0.6372`
- **R²:** `0.8824`

![Severity Scatter](severity_scatter.png)

## 4. Grad-CAM Explainability (3 Correct, 3 Wrong)

![Grad-CAM Grid](gradcam_grid.png)

## 5. Top 5 Most Confident Wrong Predictions

Total misclassified test images: **71 / 2722** (`2.61%` error rate).

| # | Image | True Class | Predicted Class | Confidence | True / Pred Sev | Diagnosis |
| ---: | :--- | :--- | :--- | ---: | ---: | :--- |
| 1 | `9305f21d-4558-49ae-b831-a7a1a4d399c2___RS_Erly.B 7417.jpg` | `Early_blight` | `Late_blight` | 99.40% | 2.03 / 1.87 | Large diffuse marginal necrosis with yellow halo resembles Late blight rather than classic concentric rings. |
| 2 | `10019e40-277e-4d69-8dee-8c034a3752a1___GHLB2ES Leaf 62.jpg` | `Late_blight` | `Tomato_Yellow_Leaf_Curl_Virus` | 99.25% | 0.01 / 0.14 | Curled, narrow leaf with minimal visible necrosis (HSV severity=0.01); Grad-CAM also attends to background edge/silhouette. |
| 3 | `1c051bf2-9fb9-4d1f-b5c3-d813c0278aca___Com.G_TgS_FL 9683.jpg` | `Target_Spot` | `Spider_mites_Two-spotted_spider_mite` | 99.06% | 0.52 / 0.56 | Early pinpoint spots and subtle lamina stippling closely resemble spider-mite feeding damage. |
| 4 | `04167585-5400-4bdb-b58b-c5e944a1ecd8___YLCV_NREC 0079.jpg` | `Tomato_Yellow_Leaf_Curl_Virus` | `Spider_mites_Two-spotted_spider_mite` | 98.08% | 0.99 / 1.58 | Mottled yellow speckling without strong leaf curl mimics spider-mite chlorosis. |
| 5 | `56f361f0-4a14-4fc1-acc4-798e6614f8fb___RS_Erly.B 8313.jpg` | `Early_blight` | `Late_blight` | 93.74% | 3.19 / 1.97 | Large diffuse marginal necrosis with yellow halo resembles Late blight rather than classic concentric rings. |

![Top 5 Confident Errors](top5_confident_errors.png)
