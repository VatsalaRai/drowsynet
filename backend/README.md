---
title: DrowsyNet API
emoji: 🌸
colorFrom: pink
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# DrowsyNet backend

FastAPI + ONNX Runtime (CPU). Endpoints: `GET /health`, `GET /model-info`, `WS /ws`.
The WebSocket receives one JSON tick per second (`ear`, `mar`, `pitch`, `closed`) and replies with
`state`, `score`, `forecast_30s`, `anomaly`. No video is received or stored.

Put `norm.json`, `metrics.json`, `gru_cls.onnx`, `gru_forecast.onnx`, `lstm_ae.onnx` (produced by
notebook 02) in `models/`. Without them the server runs a simple heuristic fallback.

Space variables: `ALLOWED_ORIGINS` = `https://vatsalarai.github.io` (origin only, no path).
Required for session storage: secret `ADMIN_TOKEN` (long random string) and secret `DATABASE_URL` (Postgres connection string, e.g. a free Neon or Supabase database; append `?sslmode=require` if missing). Without `DATABASE_URL` it falls back to SQLite, which is wiped when a free Space restarts.
Optional: `MAX_SESSIONS` (20), `MAX_SESSION_SECONDS` (1800).
