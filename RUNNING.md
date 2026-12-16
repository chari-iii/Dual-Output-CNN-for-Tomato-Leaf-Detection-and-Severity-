# Running the Project

## 1. Environment Setup

Requires **Python 3.11** (Windows CUDA GPU recommended; falls back to CPU automatically).

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(If installing `requirements.txt` directly, PyTorch CUDA wheels require `--extra-index-url https://download.pytorch.org/whl/cu126`.)*

## 2. Phase 1 — Prepare Data & Severity Pseudo-Labels

Downloads the 10-class PlantVillage tomato subset from Hugging Face (`mohanty/PlantVillage`), removes SHA-256/pixel duplicates, creates a stratified 70/15/15 split (`seed=42`), and saves `data/metadata.csv` + `results/severity_histogram.png` + `results/sample_grid.png`:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_data.py
```

## 3. Phase 2 — Smoke Test & Train

```powershell
# Quick ~300-image smoke test (1+1 epochs)
.\.venv\Scripts\python.exe scripts\train.py --smoke-test

# Full two-stage dual-output training (Stage 1: 15 epochs frozen, Stage 2: 10 epochs fine-tune)
.\.venv\Scripts\python.exe scripts\train.py

# Single-task disease-only baseline (identical schedule, for Phase 3 comparison)
.\.venv\Scripts\python.exe scripts\train.py --single-task
```

## 4. Phase 3 — Evaluate & Generate Report Figures

```powershell
.\.venv\Scripts\python.exe scripts\evaluate.py
```

Outputs `results/confusion_matrix.png`, `results/severity_scatter.png`, `results/gradcam_grid.png`, `results/top5_confident_errors.png`, `results/metrics_summary.json`, and `results/results.md`.

## 5. Phase 4 — Run the Demo Web App (One Command)

Requires the local **MongoDB** service running (`mongodb://127.0.0.1:27017` by default; override with `MONGODB_URI` / `MONGODB_DB`).

```powershell
# Optional: seed dataset metadata (18,146 samples) and training runs into MongoDB
.\.venv\Scripts\python.exe scripts\seed_mongodb.py

# Launch the web app
.\.venv\Scripts\python.exe -m app.main
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

- Health check: `GET /health`
- Prediction API: `POST /predict` (`multipart/form-data` field `file`) -> logs to MongoDB (`tomato_leaf_db.predictions`) and returns `{prediction_id, disease, raw_class, confidence, severity, is_leaf, foliage_fraction, warning}`.
- Prediction history: `GET /predictions?limit=20`
- Database stats: `GET /stats`

## 6. Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
