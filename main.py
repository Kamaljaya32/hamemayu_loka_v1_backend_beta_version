from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime, timedelta
import os
import math
import json
import joblib
import numpy as np
import pandas as pd
import httpx

# ============================================================
# 1. INISIALISASI APP
# ============================================================
app = FastAPI(
    title="Duplicate Report Detection API",
    description="LightGBM model untuk deteksi laporan duplikat",
    version="1.0.0"
)

# ============================================================
# 2. CONFIG
# ============================================================
MODEL_PATH = os.getenv("MODEL_PATH", "lightgbm_optuna_v1.joblib")
META_PATH = os.getenv("META_PATH", "lightgbm_metadata.json")
PROVIDER_BASE_URL = os.getenv("PROVIDER_BASE_URL", "https://your-provider-domain.com")
PROVIDER_HISTORY_PATH = os.getenv("PROVIDER_HISTORY_PATH", "/api/reports/history")

DEFAULT_LIMIT = int(os.getenv("DEFAULT_LIMIT", "100"))
DEFAULT_THRESHOLD = float(os.getenv("DEFAULT_THRESHOLD", "0.455"))

PAIRING_RADIUS_KM = float(os.getenv("PAIRING_RADIUS_KM", "0.10"))
PAIRING_WINDOW_HOURS = float(os.getenv("PAIRING_WINDOW_HOURS", "4"))
LABEL_RADIUS_KM = float(os.getenv("LABEL_RADIUS_KM", "0.05"))
LABEL_WINDOW_HOURS = float(os.getenv("LABEL_WINDOW_HOURS", "2"))

# ============================================================
# 3. LOAD MODEL & METADATA
# ============================================================
print("Loading model...")
model = joblib.load(MODEL_PATH)

metadata = {}
if os.path.exists(META_PATH):
    with open(META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

FEATURE_NAMES = metadata.get(
    "feature_names",
    ["hour_i", "hour_j", "dow_i", "month_i", "days_to_close_i", "days_to_close_j", "dtc_diff", "kat_enc"]
)
THRESHOLD = float(metadata.get("optimal_threshold", DEFAULT_THRESHOLD))

print("✅ Model loaded")
print("Threshold:", THRESHOLD)
print("Features:", FEATURE_NAMES)

# ============================================================
# 4. PYDANTIC MODELS
# ============================================================
class Location(BaseModel):
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)

class NewReport(BaseModel):
    time_report: datetime
    location: Location
    category: str = Field(..., min_length=1)

class PredictRequest(BaseModel):
    new_report: NewReport

class DuplicateDetails(BaseModel):
    matching_report_id: Optional[str] = None
    confidence_percentage: float
    calculated_distance_meters: float
    calculated_time_diff_minutes: float

class PredictResponse(BaseModel):
    status: int
    is_duplicate: bool
    duplicate_details: DuplicateDetails

# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================
def normalize_category(cat: str) -> str:
    cat = cat.strip().upper()
    mapping = {
        "TRASH": "WASTE",
        "WASTE": "WASTE",
        "LIGHT": "LIGHTING",
        "LIGHTING": "LIGHTING",
        "OTHER": "OTHER",
        "PUBLIC": "PUBLIC_FACILITIES",
        "PUBLIC_FACILITIES": "PUBLIC_FACILITIES",
        "ROAD": "ROAD_AND_SIDEWALK",
        "ROAD_AND_SIDEWALK": "ROAD_AND_SIDEWALK",
        "SIGNS": "SIGNS_AND_MARKINGS",
        "SIGNS_AND_MARKINGS": "SIGNS_AND_MARKINGS",
        "TREE": "TREES_AND_GREEN_SPACE",
        "TREES_AND_GREEN_SPACE": "TREES_AND_GREEN_SPACE",
    }
    return mapping.get(cat, cat)

def category_to_enc(cat: str) -> int:
    mapping = {
        "LIGHTING": 0,
        "OTHER": 1,
        "PUBLIC_FACILITIES": 2,
        "ROAD_AND_SIDEWALK": 3,
        "SIGNS_AND_MARKINGS": 4,
        "TREES_AND_GREEN_SPACE": 5,
        "WASTE": 6,
    }
    return mapping.get(cat, -1)

def haversine_meters(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    d1 = math.radians(lat2 - lat1)
    d2 = math.radians(lon2 - lon1)
    a = math.sin(d1 / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(d2 / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))

def build_features(new_report: NewReport, hist_time_report: datetime, hist_days_to_close: float) -> np.ndarray:
    new_dt = pd.to_datetime(new_report.time_report)
    hist_dt = pd.to_datetime(hist_time_report)
    kat_enc = category_to_enc(normalize_category(new_report.category))

    features = [
        float(new_dt.hour),
        float(hist_dt.hour),
        float(new_dt.dayofweek),
        float(new_dt.month),
        0.0,
        float(hist_days_to_close or 0.0),
        abs(0.0 - float(hist_days_to_close or 0.0)),
        float(kat_enc),
    ]
    return np.array([features], dtype=np.float32)

async def fetch_history(category: str, start_time: datetime, limit: int = DEFAULT_LIMIT):
    url = f"{PROVIDER_BASE_URL.rstrip('/')}{PROVIDER_HISTORY_PATH}"
    params = {
        "category": category,
        "start_time": start_time.isoformat(),
        "limit": limit,
    }
    async with httpx.AsyncClient() as client:
        resp = await client.get(url, params=params, timeout=20.0)

    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=resp.text)

    return resp.json()

# ============================================================
# 6. ROOT
# ============================================================
@app.get("/")
def root():
    return {
        "message": "Duplicate Report Detection API is running",
        "docs": "/docs"
    }

# ============================================================
# 7. ENDPOINT: HEALTH CHECK
# ============================================================
@app.get("/health")
def health():
    return {"status": "healthy", "model": "lightgbm_optuna_v1"}

# ============================================================
# 8. ENDPOINT: MODEL INFO
# ============================================================
@app.get("/model/info")
def model_info():
    return {
        "model_name": metadata.get("model", "LightGBM_Optuna_GPU"),
        "framework": "LightGBM / joblib",
        "feature_names": FEATURE_NAMES,
        "optimal_threshold": THRESHOLD,
        "requires_scaler": False
    }

# ============================================================
# 9. ENDPOINT: PREDICT
# ============================================================
@app.post("/predict", response_model=PredictResponse)
async def predict(data: PredictRequest):
    try:
        new_report = data.new_report
        category = normalize_category(new_report.category)
        start_time = new_report.time_report - timedelta(hours=PAIRING_WINDOW_HOURS)

        history = await fetch_history(category=category, start_time=start_time, limit=DEFAULT_LIMIT)
        reports = history.get("reports", {})

        if not reports:
            raise HTTPException(status_code=404, detail={"status": 404, "error": "no data"})

        best_prob = -1.0
        best_report_id = None
        best_distance = None
        best_time_diff = None

        for report_id, item in reports.items():
            hist_time = pd.to_datetime(item.get("time_report"))
            if pd.isna(hist_time):
                continue

            loc = item.get("location", {})
            hist_lat = float(loc.get("latitude"))
            hist_lon = float(loc.get("longitude"))

            distance_m = haversine_meters(
                new_report.location.latitude,
                new_report.location.longitude,
                hist_lat,
                hist_lon
            )

            time_diff_minutes = abs((pd.to_datetime(new_report.time_report) - hist_time).total_seconds()) / 60.0

            if distance_m > PAIRING_RADIUS_KM * 1000:
                continue
            if time_diff_minutes > PAIRING_WINDOW_HOURS * 60:
                continue

            hist_close = item.get("time_close")
            days_to_close = 0.0
            if hist_close is not None:
                try:
                    t_close = pd.to_datetime(hist_close)
                    days_to_close = max(0.0, (t_close - hist_time).total_seconds() / 86400.0)
                except:
                    days_to_close = 0.0

            x = build_features(new_report, hist_time, days_to_close)
            prob = float(model.predict_proba(x)[0][1])

            if prob > best_prob:
                best_prob = prob
                best_report_id = report_id
                best_distance = distance_m
                best_time_diff = time_diff_minutes

        if best_report_id is None:
            raise HTTPException(status_code=404, detail={"status": 404, "error": "no data"})

        is_dup = best_prob >= THRESHOLD

        return PredictResponse(
            status=200,
            is_duplicate=is_dup,
            duplicate_details=DuplicateDetails(
                matching_report_id=best_report_id if is_dup else None,
                confidence_percentage=round(best_prob * 100.0, 2),
                calculated_distance_meters=round(best_distance, 2),
                calculated_time_diff_minutes=round(best_time_diff, 2)
            )
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================
# 10. RUN: uvicorn main:app --host 0.0.0.0 --port 7860
# ============================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)