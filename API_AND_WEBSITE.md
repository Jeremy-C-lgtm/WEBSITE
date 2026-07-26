# API And Website

The active API model is configured in `configs/api_model.yaml`.

The deployment checkpoint is the stripped CPU inference file:

```text
model/balanced_hard_inference_cpu.pt
```

This is the balanced-hard model selected for the API. It is about 45 MB and does
not include optimizer/training state.

## Run The API

```bash
pip install -r backend_api/requirements.txt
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

Vercel is configured to deploy only the static `website/` folder. The Python API
and model are kept in this GitHub repo, but intentionally excluded from the
Vercel bundle because PyTorch video inference is too large for Vercel serverless
function limits.
