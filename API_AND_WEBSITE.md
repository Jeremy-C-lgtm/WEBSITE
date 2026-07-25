# API And Website

The active API model is configured in `configs/api_model.yaml`.

The checkpoint file is not committed to git. For local API inference, keep this
file in place:

```text
checkpoints/hard_train_only_4models_dark50_20260724_balanced_batches_dropout20_lr2e3/stage2/best.pt
```

## Run The API

```bash
pip install -r requirements-api.txt
uvicorn backend_api.app:app --host 127.0.0.1 --port 8000
```

Endpoints:

```text
GET  /health
GET  /model
POST /predict/video
```

`POST /predict/video` accepts a video file upload and optional `start_sec` and
`end_sec` query parameters.

## Run The Website

Open this file in a browser:

```text
website/index.html
```

The page defaults to:

```text
http://127.0.0.1:8000
```

Start the API first, then upload a clip from the website.

## Vercel

Vercel is configured to deploy only the static `website/` folder. The Python
model API is intentionally excluded from Vercel because PyTorch video inference
is too large for Vercel serverless function limits.
