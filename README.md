# Dual-Output CNN for Tomato Leaf Disease Detection & Severity Quantification

A single multi-task **ResNet-50** model that takes one tomato leaf image (`224×224×3`) and jointly predicts:
1. **Disease class** (10 PlantVillage tomato classes via softmax classification)
2. **Disease severity score** on a **0–10 scale** (linear regression head)

> **Important Severity Caveat:** Public PlantVillage images do **not** include expert agronomic severity ratings. All severity targets in this project are **color-heuristic pseudo-labels** computed from HSV non-green leaf area (`S > 60`, `V > 40`, healthy green `H in [32, 90]`). The regression head learns to approximate this visual proxy, not human-annotated clinical severity.

---

## 1. Problem Statement

Crop disease diagnosis pipelines often classify the disease type without quantifying how severely the leaf is affected. Training a single shared backbone with two task heads provides both **what disease is present** and **how much of the leaf area appears non-healthy**, reducing duplicate feature extraction and inference cost in field/edge deployments.

---

## 2. Dataset & Preprocessing

- **Source:** Tomato color subset of **PlantVillage** (`mohanty/PlantVillage` on Hugging Face), downloaded via HTTP byte-range zip extraction.
- **Classes:** All **10 tomato classes** (`18,160` raw images -> `18,146` unique images after removing `14` exact SHA-256 within-class duplicates; `0` cross-class or pixel-only duplicates).
- **Split:** Stratified `70 / 15 / 15` (`train = 12,702`, `val = 2,722`, `test = 2,722`, `seed = 42`), verified for zero hash overlap across splits.
- **Class Imbalance:** `14.36×` ratio between `Tomato_Yellow_Leaf_Curl_Virus` (`5,357`, `29.52%`) and `Tomato_mosaic_virus` (`373`, `2.06%`).

### Severity Pseudo-Label Formula (`src/severity.py`)
1. Convert BGR image to OpenCV HSV (`H: 0–179`, `S: 0–255`, `V: 0–255`).
2. `leaf_mask = (S > 60) & (V > 40)` — removes grey/white/bluish background cloth and deep shadows (tuned from baseline `S > 40, H in [35, 85]`, which gave healthy leaves `mean = 1.68` due to background bleed; tuned values bring `healthy` to `mean = 0.352`, `median = 0.207`).
3. `healthy_mask = leaf_mask & (H >= 32) & (H <= 90)`.
4. `severity = clip(10 * (leaf_pixels - healthy_pixels) / leaf_pixels, 0, 10)`.

![Severity Histogram](results/severity_histogram.png)

---

## 3. Model Architecture

Built in PyTorch (`torch 2.14.1+cu126`, `torchvision 0.29.1+cu126`) so training runs natively on the local NVIDIA RTX 3050 GPU (native Windows TensorFlow `>2.10` is CPU-only).

```mermaid
flowchart LR
    I["Input RGB Image (224x224x3)"] --> A["Training-Only Augmentation\n(H/V Flip, Affine ±18° & Zoom 0.85–1.15, Brightness/Contrast 0.15)"]
    A --> N["ImageNet Normalization\n(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])"]
    N --> B["ResNet-50 Backbone\n(IMAGENET1K_V2, no top, GAP -> 2048-d)"]
    B --> D["Dropout (p = 0.3)"]
    D --> H1["Head 1: Disease\nLinear(2048 -> 10) + Softmax"]
    D --> H2["Head 2: Severity\nLinear(2048 -> 64) -> ReLU -> Linear(64 -> 1)"]
```

### Two-Stage Training Schedule
- **Loss:** `CrossEntropyLoss` (weight `1.0`) + `MSELoss` (weight `0.5`)
- **Stage 1 (15 epochs):** ResNet-50 backbone frozen (including frozen `BatchNorm2d` eval mode), `Adam(lr=1e-3)`, batch size `32`.
- **Stage 2 (10 epochs):** Unfreeze last `30` backbone leaf modules (`15,819,776` backbone params), `Adam(lr=1e-5)`, batch size `32`.
- **Callbacks:** `EarlyStopping(patience=4)` restoring best validation weights + `ReduceLROnPlateau(factor=0.5, patience=2)`.

![Training Curves](results/training_curves.png)

---

## 4. Results (Held-Out Test Set, N = 2,722)

| Model | Test Accuracy | Macro F1 | Weighted F1 | Severity MAE (0–10) | Severity RMSE | Severity R² |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dual-Output ResNet-50** | **97.39%** | **0.9675** | **0.9739** | **0.3877** | **0.6372** | **0.8824** |
| Single-Task ResNet-50 (baseline) | 97.72% | 0.9720 | 0.9772 | N/A | N/A | N/A |
| Delta (Dual − Single) | -0.33 pp | -0.0045 | -0.0033 | — | — | — |

- Adding the severity regression head trades **0.33 percentage points** of classification accuracy (light multi-task regularization/interference on the shared representation) in exchange for continuous `0–10` severity prediction (`MAE = 0.3877`, `R² = 0.8824`) in the same forward pass.
- Full per-class metrics, confusion matrix, severity scatter plot, Grad-CAM heatmaps, and top-5 error analysis are in [results/results.md](results/results.md).

| Confusion Matrix | Severity Scatter |
| :---: | :---: |
| ![Confusion Matrix](results/confusion_matrix.png) | ![Severity Scatter](results/severity_scatter.png) |

| Grad-CAM Explainability | Top-5 Confident Errors |
| :---: | :---: |
| ![Grad-CAM Grid](results/gradcam_grid.png) | ![Top-5 Confident Errors](results/top5_confident_errors.png) |

---

## 5. How to Train, Evaluate, and Run the Demo

See [RUNNING.md](RUNNING.md) for full setup instructions. Quick commands:

```powershell
# 1. Prepare data & pseudo-labels
.\.venv\Scripts\python.exe scripts\prepare_data.py

# 2. Smoke test (~300 images) and full training
.\.venv\Scripts\python.exe scripts\train.py --smoke-test
.\.venv\Scripts\python.exe scripts\train.py
.\.venv\Scripts\python.exe scripts\train.py --single-task

# 3. Evaluate both models & generate figures
.\.venv\Scripts\python.exe scripts\evaluate.py

# 4. (Optional) Seed dataset metadata & training runs into MongoDB
.\.venv\Scripts\python.exe scripts\seed_mongodb.py

# 5. Launch the web demo app (one command -> http://127.0.0.1:8000)
.\.venv\Scripts\python.exe -m app.main
```

### Database (MongoDB)
- **Database:** `tomato_leaf_db` (`MONGODB_URI=mongodb://127.0.0.1:27017` by default, handled by [app/db.py](app/db.py))
- **Collections:**
  - `predictions` — populated automatically on every `POST /predict` call (`filename`, `disease`, `raw_class`, `confidence`, `severity`, `is_leaf`, `foliage_fraction`, `created_at`) and viewed in the UI or `GET /predictions`.
  - `dataset_samples` — `18,146` image metadata records (`split`, `class_name`, `severity`, hashes) seeded by [scripts/seed_mongodb.py](scripts/seed_mongodb.py).
  - `training_runs` — dual-output and baseline evaluation metrics and epoch histories seeded by [scripts/seed_mongodb.py](scripts/seed_mongodb.py).
- **Health & Stats endpoints:** `GET /health` and `GET /stats`.

![Demo Screenshot](results/demo_screenshot.png)

---

## 6. Project Structure

```text
├── app/
│   ├── db.py                  # MongoDB persistence (predictions, stats)
│   ├── main.py                # FastAPI server (GET /, /health, /predictions, /stats, POST /predict)
│   └── static/index.html      # Drag-and-drop web UI with 0-10 severity bar & history
├── data/
│   ├── <class_name>/*.jpg     # 18,146 deduplicated PlantVillage tomato images
│   └── metadata.csv           # Stratified 70/15/15 split + severity pseudo-labels
├── models/
│   ├── best_dual_model.pt     # Trained dual-output ResNet-50 checkpoint
│   └── baseline_single_model.pt
├── results/                   # Evaluation figures, training curves, results.md
├── scripts/
│   ├── prepare_data.py        # Phase 1: download, dedup, split, severity plots
│   ├── train.py               # Phase 2: smoke test & two-stage training
│   ├── evaluate.py            # Phase 3: test metrics, baseline, Grad-CAM, errors
│   └── seed_mongodb.py        # Seed dataset_samples & training_runs into MongoDB
├── src/
│   ├── dataset.py             # PyTorch Dataset & DataLoaders
│   ├── model.py               # DualOutputResNet50 architecture
│   └── severity.py            # HSV lesion-area severity proxy
├── tests/
│   └── test_app_and_severity.py
├── README.md
├── RUNNING.md
└── requirements.txt
```

---

## 7. Limitations & Future Work

- **Proxy Severity Ground Truth:** Severity scores reflect non-green pixel area under controlled PlantVillage backgrounds, not expert pathological ratings (e.g., mild yellow chlorosis overlapping `H >= 32` or dark tiny lesions `V <= 40` can be underscored, and specular leaf glare can inflate scores).
- **Lab-Background Domain Shift:** PlantVillage uses single detached leaves on uniform studio backgrounds. Real field photos with cluttered soil/sky/multiple leaves will degrade accuracy unless fine-tuned on field datasets (e.g., PlantDoc) or paired with leaf segmentation.
- **Class Imbalance:** `Tomato_mosaic_virus` (`373` images) is `14.4×` smaller than `Tomato_Yellow_Leaf_Curl_Virus` (`5,357`); class-weighted or focal loss could further improve minority recall.
- **Future Work:** Replace HSV pseudo-labels with expert-scored severity annotations (ordinal/continuous), add leaf segmentation (`U-Net`/`SAM`) before HSV scoring for field photos, and integrate live Grad-CAM overlays into the FastAPI demo UI.
