# DrowsyNet

Multi-modal driver drowsiness monitoring: in-browser face landmarks (EAR, MAR, head pitch) plus a time-series model
(GRU classifier, GRU/LSTM forecaster, LSTM autoencoder) served over a WebSocket. Built by **Vatsala Rai**.

```
index.html  single self-contained site: Home, Live monitor, History, How it works, Admin (hash routes #home #monitor #history #about #admin)
backend/    FastAPI + ONNX Runtime + session database (Docker, Hugging Face Space)
notebooks/  01 extract features · 02 train/evaluate/export · 03 YOLO eye-state (offline)
```

## Run order
1. **Colab notebook 01** (CPU) then **02** (T4 GPU). Optionally **03**. Files land in Drive under `drowsynet/`.
2. Download `gru_cls.onnx`, `gru_forecast.onnx`, `lstm_ae.onnx`, `norm.json`, `metrics.json` from `drowsynet/models/` into `backend/models/`.
3. **Database** (so sessions are stored centrally, not per device): create a free Postgres database (Neon or Supabase) and copy its connection string.
4. **Backend**: create a Hugging Face Space (SDK: Docker), upload the contents of `backend/`. In Space settings add
   variable `ALLOWED_ORIGINS=https://vatsalarai.github.io` and secrets `DATABASE_URL` (the connection string, with `?sslmode=require`) and
   `ADMIN_TOKEN` (a long random string, e.g. from a password manager). Check `https://<your-space>.hf.space/model-info` says `"mode": "onnx"`.
5. **Frontend**: in `index.html` set `BACKEND_WS = "wss://<your-space>.hf.space/ws"` (CONFIG block at the top of the script). Push the repo root to GitHub, then
   Settings > Pages > Source: GitHub Actions. Site: `https://VatsalaRai.github.io/<repo>/`. Open `#admin` and enter your token to see all sessions.
6. Copy your measured tables from notebook 02 into the Results section of `about.html`.

Without steps 1-4 the site still works in local demo mode (heuristic score computed in the browser).

## Local preview
`python -m http.server 8000` in the repo root, open `http://localhost:8000` (camera works on localhost).
Backend: `cd backend && pip install -r requirements.txt && uvicorn app:app --port 7860`.

## Data and privacy
The server stores only a per-session summary (random device ID, start time, length, scores, PERCLOS, yawns). No video, images, names or emails.
The consent text on the monitor page says so. Admin endpoints need `ADMIN_TOKEN`; failed attempts are rate-limited. If you collect data from
people outside your own testing, tell them how long you keep it and delete on request (Admin page has per-row and bulk delete).

## Notes
- Free Hugging Face Spaces sleep when idle; the first connection can take a minute.
- Ultralytics YOLO (notebook 03) is AGPL-3.0.
- Research prototype trained on webcam-style data; not safety-certified.
