# SkyLogic · SODA-A ConvNeXt Classifier

A production-quality app that serves the SODA-A **ConvNeXt** crop classifier behind
a modern **React + Vite + Material UI** dashboard. The classifier labels a single
object crop (it is *not* a detector). The FastAPI backend loads the model once at
startup and serves the built frontend, so the whole thing runs from one process.

```
backend/
  main.py        FastAPI app (endpoints + startup loading)
  inference.py   ConvNeXt classifier + Models container
  config.py      env-driven configuration
frontend/        React + Vite + MUI dashboard (src/, dist/)
models/          ConvNeXt classifier weights
```

## SODA-A classes (ConvNeXt, fixed `id2label` order)

```
0 airplane   1 container   2 helicopter   3 large-vehicle   4 ship
5 small-vehicle   6 storage-tank   7 swimming-pool   8 windmill
```

## 1. Provide the classifier

Copy the trained ConvNeXt classifier into `models/` (see
[models/README.md](models/README.md)):

```
models/convnext_soda_a/      # HF ConvNeXt folder: config.json (id2label) + weights
```

Or set `CLASSIFIER_MODEL_PATH` elsewhere. Copy `.env.example` to `.env` to customise.

> The app starts even if the model is missing — `GET /health` reports whether it
> loaded, and `/classify` returns a clear `503` until the artifact is present.

## 2. Backend

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate           # macOS / Linux

pip install -r requirements.txt
uvicorn backend.main:app --port 8000
```

## 3. Frontend (Node.js 18+)

```bash
cd frontend
npm install
npm run build        # outputs frontend/dist
```

Open **http://localhost:8000/**. For hot-reload dev: `npm run dev` (proxies to :8000).

## 4. Docker

```bash
docker compose up --build
# UI + API on http://localhost:8000/
```

## API

| Method | Path        | Description |
|--------|-------------|-------------|
| GET    | `/health`   | service status + whether the classifier loaded |
| GET    | `/classes`  | classifier class list (config `id2label` order) |
| POST   | `/classify` | form field `file` (image) + optional `top_k`; returns top-k `{label, probability}` |

```bash
curl -F "file=@crop.png" -F "top_k=5" http://localhost:8000/classify
```

## Configuration (env vars)

| Variable | Default | Purpose |
|----------|---------|---------|
| `CLASSIFIER_MODEL_PATH` | `models/convnext_soda_a` | HF ConvNeXt folder |
| `DEVICE` | `auto` | `auto` / `cpu` / `cuda` |
| `CORS_ORIGINS` | `*` | allowed frontend origins |

## Notes

- Classification preprocessing uses the model's own Hugging Face processor, and
  class order is taken from `model.config.id2label`, so labels always match training.
- This is a **single-stage classifier**: it expects a cropped object image. There is
  no object detector in the pipeline.
