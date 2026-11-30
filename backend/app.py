"""DrowsyNet backend: WebSocket inference over per-second driver signals.
Each tick = {ear, mar, pitch, closed}. No video or images are received or stored."""
import asyncio, csv, hmac, io, json, os, time
from datetime import datetime, timezone
from collections import deque
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, WebSocket
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, Field

MODELS = Path(__file__).parent / "models"
ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "https://vatsalarai.github.io,http://localhost:8000,http://127.0.0.1:8000").split(",") if o.strip()]
MAX_SESSIONS = int(os.getenv("MAX_SESSIONS", "20"))
MAX_SECONDS = int(os.getenv("MAX_SESSION_SECONDS", "1800"))
WIN = 60
ACTIVE = 0
import db
try:
    db.init()
except Exception as e:
    print('database init failed:', e)
FAILS, POSTS = {}, {}


def load_models():
    m = {"norm": None, "cls": None, "fc": None, "ae": None, "metrics": None}
    try:
        import onnxruntime as ort
        if (MODELS / "norm.json").exists():
            m["norm"] = json.loads((MODELS / "norm.json").read_text())
        if (MODELS / "metrics.json").exists():
            m["metrics"] = json.loads((MODELS / "metrics.json").read_text())
        for key, fname in (("cls", "gru_cls.onnx"), ("fc", "gru_forecast.onnx"), ("ae", "lstm_ae.onnx")):
            p = MODELS / fname
            if p.exists():
                s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
                m[key] = (s, s.get_inputs()[0].name)
        if m["norm"] is None:
            m["cls"] = m["fc"] = m["ae"] = None  # models need normalisation stats
    except Exception as e:  # keep serving with heuristics
        print("model load failed, using heuristics:", e)
    return m


M = load_models()


class Tick(BaseModel):
    ear: float = Field(ge=0, le=1)
    mar: float = Field(ge=0, le=5)
    pitch: float = Field(ge=-2, le=3)
    closed: float = Field(ge=0, le=1)


class Session:
    def __init__(self):
        self.buf = deque(maxlen=WIN)
        self.state, self.cand, self.streak = "Alert", None, 0
        self.yawns, self.yawing, self.base = 0, False, []

    def step(self, t: Tick) -> dict:
        self.buf.append([t.ear, t.mar, t.pitch, t.closed])
        if t.mar > 0.6:
            if not self.yawing:
                self.yawns, self.yawing = self.yawns + 1, True
        else:
            self.yawing = False
        n = len(self.buf)
        if n < 20:
            return {"state": "Warming up", "score": None, "forecast_30s": None, "anomaly": False, "n": n}
        real = np.array(self.buf, dtype=np.float32)
        X = real if n == WIN else np.vstack([np.repeat(real[:1], WIN - n, 0), real])
        closed = real[:, 3]
        xn, norm = None, M["norm"]
        if norm:
            xn = ((X - np.array(norm["mean"], np.float32)) / np.array(norm["std"], np.float32))[None].astype(np.float32)

        if M["cls"] and xn is not None:
            lg = M["cls"][0].run(None, {M["cls"][1]: xn})[0][0]
            p = np.exp(lg - lg.max()); p /= p.sum()
            score = float(p[1] * 0.5 + p[2])
        else:
            score = float(min(1.0, closed.mean() * 2 + min(self.yawns, 5) * 0.04))

        if M["fc"] and xn is not None:
            fc = float(np.clip(M["fc"][0].run(None, {M["fc"][1]: xn})[0].reshape(-1)[0], 0, 1))
        else:
            recent = closed[-30:]
            slope = float(np.polyfit(np.arange(len(recent)), recent, 1)[0]) if len(recent) >= 10 else 0.0
            fc = float(np.clip(recent.mean() + slope * 30, 0, 1))

        if M["ae"] and xn is not None:
            rec = M["ae"][0].run(None, {M["ae"][1]: xn})[0]
            anomaly = bool(((rec - xn) ** 2).mean() > norm["ae_threshold"])
        else:
            if len(self.base) < 30:
                self.base.append(float(closed[-1])); anomaly = False
            else:
                mu, sd = float(np.mean(self.base)), float(np.std(self.base))
                anomaly = bool(closed[-10:].mean() > mu + 3 * max(sd, 0.05))

        raw = "Very drowsy" if score > 0.6 else "Drowsy" if score > 0.3 else "Alert"
        if raw == self.state:
            self.cand, self.streak = None, 0
        else:
            self.streak = self.streak + 1 if raw == self.cand else 1
            self.cand = raw
            if self.streak >= 3:
                self.state, self.cand, self.streak = raw, None, 0
        return {"state": self.state, "score": round(score, 3), "forecast_30s": round(fc, 3), "anomaly": anomaly, "n": n}


app = FastAPI(title="DrowsyNet API")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST", "DELETE"], allow_headers=["Authorization", "Content-Type"])


@app.get("/health")
def health():
    return {"ok": True, "active_sessions": ACTIVE}


@app.get("/model-info")
def model_info():
    return {"window_seconds": WIN, "features": ["ear", "mar", "pitch", "closed"],
            "models_loaded": {k: bool(M[k]) for k in ("cls", "fc", "ae")},
            "mode": "onnx" if M["cls"] else "heuristic fallback",
            "metrics": M["metrics"],
            "limits": "Research prototype trained on webcam-style data; not safety-certified."}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    global ACTIVE
    if ws.headers.get("origin") not in ORIGINS:
        await ws.close(code=1008); return
    if ACTIVE >= MAX_SESSIONS:
        await ws.close(code=1013); return
    await ws.accept()
    ACTIVE += 1
    sess, t0, last = Session(), time.time(), 0.0
    try:
        while True:
            try:
                raw = await asyncio.wait_for(ws.receive_text(), timeout=90)
            except asyncio.TimeoutError:
                break
            now = time.time()
            if now - t0 > MAX_SECONDS:
                await ws.send_text(json.dumps({"end": True})); break
            if now - last < 0.5:
                continue
            last = now
            try:
                tick = Tick(**json.loads(raw))
            except Exception:
                continue
            out = await asyncio.to_thread(sess.step, tick)
            await ws.send_text(json.dumps(out))
    except Exception:
        pass
    finally:
        ACTIVE -= 1
        try:
            await ws.close()
        except Exception:
            pass


# ---------------------------------------------------------------- session storage + admin
class SessionIn(BaseModel):
    client_id: str = Field(pattern=r"^[A-Za-z0-9-]{8,64}$")
    start: int = Field(ge=0, le=4102444800000)
    secs: int = Field(ge=0, le=86400)
    avgScore: float = Field(ge=0, le=1)
    maxScore: float = Field(ge=0, le=1)
    drowsyPct: float = Field(ge=0, le=1)
    avgPerclos: float = Field(ge=0, le=1)
    yawns: int = Field(ge=0, le=10000)
    mode: str = Field(pattern="^(server|local)$")
    series: list[float] = Field(default_factory=list, max_length=400)


def client_ip(r: Request) -> str:
    return r.headers.get("x-forwarded-for", "").split(",")[0].strip() or (r.client.host if r.client else "?")


@app.post("/sessions")
def save_session(body: SessionIn, request: Request):
    ip, now = client_ip(request), time.time()
    if len(POSTS) > 5000: POSTS.clear()
    hits = [t for t in POSTS.get(ip, []) if now - t < 3600]
    if len(hits) >= 30:
        raise HTTPException(429, "Too many sessions from this address")
    POSTS[ip] = hits + [now]
    db.insert({"id": f"{body.client_id}-{body.start}", "client_id": body.client_id, "started_ms": body.start, "secs": body.secs,
               "avg_score": body.avgScore, "max_score": body.maxScore, "drowsy_pct": body.drowsyPct, "avg_perclos": body.avgPerclos,
               "yawns": body.yawns, "mode": body.mode, "series": [round(float(x), 3) for x in body.series],
               "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    return {"ok": True}


def require_admin(request: Request, authorization: str = Header(default="")):
    token = os.getenv("ADMIN_TOKEN", "")
    if not token:
        raise HTTPException(503, "Admin access is not configured")
    ip, now = client_ip(request), time.time()
    if len(FAILS) > 5000: FAILS.clear()
    fails = [t for t in FAILS.get(ip, []) if now - t < 900]
    if len(fails) >= 10:
        raise HTTPException(429, "Too many attempts, try later")
    given = authorization[7:] if authorization.startswith("Bearer ") else ""
    if not hmac.compare_digest(given.encode(), token.encode()):
        FAILS[ip] = fails + [now]
        raise HTTPException(401, "Unauthorized")
    FAILS.pop(ip, None)


@app.get("/admin/sessions", dependencies=[Depends(require_admin)])
def admin_sessions(limit: int = 1000):
    return {"sessions": db.list_all(max(1, min(limit, 5000)))}


@app.get("/admin/export.csv", dependencies=[Depends(require_admin)])
def admin_export():
    rows = db.list_all(5000)
    out = io.StringIO(); w = csv.writer(out)
    w.writerow(["id", "client_id", "start_utc", "seconds", "avg_score", "max_score", "drowsy_share", "avg_perclos", "yawns", "mode", "created_at"])
    for r in rows:
        w.writerow([r["id"], r["client_id"], datetime.fromtimestamp(r["started_ms"] / 1000, timezone.utc).isoformat(timespec="seconds"),
                    r["secs"], r["avg_score"], r["max_score"], r["drowsy_pct"], r["avg_perclos"], r["yawns"], r["mode"], r["created_at"]])
    return Response(out.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=drowsynet_sessions.csv"})


@app.delete("/admin/sessions/{sid}", dependencies=[Depends(require_admin)])
def admin_delete(sid: str):
    db.delete(sid); return {"ok": True}


@app.delete("/admin/sessions", dependencies=[Depends(require_admin)])
def admin_delete_all():
    db.delete_all(); return {"ok": True}
